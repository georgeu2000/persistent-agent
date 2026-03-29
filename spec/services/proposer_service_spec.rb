require "rails_helper"

RSpec.describe ProposerService do
  let(:competition) do
    KaggleCompetition.create!(
      name: "House Prices",
      slug: "house-prices",
      metric: "RMSE",
      higher_is_better: false
    )
  end

  let(:limits_json) { '{"max_n_folds": 5, "max_iterations": 1000}' }
  let(:feature_space_json) { '{"log_transformable": ["GrLivArea"]}' }
  let(:leaderboard_output) { "rank  team  score\n---  ---  ---\n1  top_team  0.10" }
  let(:submissions_output) { "no submissions" }
  let(:llm_response) do
    '{"reasoning": "test reasoning", "summary": "test summary", "model": "lightgbm", "n_estimators": 100}'
  end
  let(:logger) { instance_double(Logger, info: nil, warn: nil) }

  subject { described_class.new(competition, logger: logger) }

  before do
    # Stub plateau analysis (no-op by default)
    allow(AnalyzePlateau).to receive(:call)

    # Stub Python subprocess calls
    allow(Open3).to receive(:capture2)
      .with(described_class::PYTHON, "-m", "solvers.solve", "limits")
      .and_return([ limits_json, double(success?: true) ])

    allow(Open3).to receive(:capture2)
      .with(described_class::PYTHON, "-m", "solvers.solve", "feature_space", "house-prices")
      .and_return([ feature_space_json, double(success?: true) ])

    # Stub Kaggle CLI (now uses Open3.capture2 with argv)
    allow(Open3).to receive(:capture2)
      .with(described_class::KAGGLE_BIN, "competitions", "leaderboard", "house-prices", "--show")
      .and_return([ leaderboard_output, double(success?: true) ])

    allow(Open3).to receive(:capture2)
      .with(described_class::KAGGLE_BIN, "competitions", "submissions", "house-prices")
      .and_return([ submissions_output, double(success?: true) ])

    # Stub Claude CLI
    allow(Open3).to receive(:capture2)
      .with("claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1", stdin_data: anything)
      .and_return([ llm_response, double(success?: true, exitstatus: 0) ])
  end

  describe "#call" do
    it "creates a pending experiment" do
      subject.call
      exp = competition.experiments.last
      expect(exp).to be_present
      expect(exp.status).to eq("pending")
    end

    it "stores parsed config (without reasoning/summary)" do
      subject.call
      exp = competition.experiments.last
      expect(exp.config["model"]).to eq("lightgbm")
      expect(exp.config["n_estimators"]).to eq(100)
      expect(exp.config).not_to have_key("reasoning")
      expect(exp.config).not_to have_key("summary")
    end

    it "stores reasoning and summary separately" do
      subject.call
      exp = competition.experiments.last
      expect(exp.reasoning).to eq("test reasoning")
      expect(exp.summary).to eq("test summary")
    end

    it "calls Python for limits" do
      subject.call
      expect(Open3).to have_received(:capture2)
        .with(described_class::PYTHON, "-m", "solvers.solve", "limits")
    end

    it "calls Python for feature_space" do
      subject.call
      expect(Open3).to have_received(:capture2)
        .with(described_class::PYTHON, "-m", "solvers.solve", "feature_space", "house-prices")
    end

    it "calls Kaggle via Open3 (no shell interpolation)" do
      subject.call
      expect(Open3).to have_received(:capture2)
        .with(described_class::KAGGLE_BIN, "competitions", "leaderboard", "house-prices", "--show")
    end

    it "calls Claude CLI with prompt" do
      subject.call
      expect(Open3).to have_received(:capture2)
        .with("claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1", stdin_data: anything)
    end
  end

  describe "submit flag" do
    context "when LLM includes submit: true" do
      let(:llm_response) do
        '{"reasoning": "need LB validation", "summary": "test submit", "model": "ridge", "submit": true}'
      end

      it "sets submit_requested on the experiment" do
        subject.call
        exp = competition.experiments.last
        expect(exp.submit_requested).to be true
      end

      it "strips submit from the config" do
        subject.call
        exp = competition.experiments.last
        expect(exp.config).not_to have_key("submit")
      end
    end

    context "when LLM does not include submit" do
      it "defaults submit_requested to false" do
        subject.call
        exp = competition.experiments.last
        expect(exp.submit_requested).to be false
      end
    end
  end

  describe "error handling" do
    it "raises ProposerService::Error when higher_is_better is nil" do
      competition.update_attribute(:higher_is_better, nil)
      expect { subject.call }.to raise_error(ProposerService::Error, /higher_is_better/)
    end

    it "raises ProposerService::Error when Claude CLI fails" do
      allow(Open3).to receive(:capture2)
        .with("claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1", stdin_data: anything)
        .and_return([ "error output", double(success?: false, exitstatus: 1) ])
      expect { subject.call }.to raise_error(ProposerService::Error, /Claude CLI failed/)
    end

    it "raises ProposerService::Error when response has no JSON" do
      allow(Open3).to receive(:capture2)
        .with("claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1", stdin_data: anything)
        .and_return([ "no json here", double(success?: true, exitstatus: 0) ])
      expect { subject.call }.to raise_error(ProposerService::Error, /no JSON/)
    end

    it "raises ProposerService::Error when LLM response missing summary" do
      no_summary = '{"reasoning": "ok", "model": "lightgbm"}'
      allow(Open3).to receive(:capture2)
        .with("claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1", stdin_data: anything)
        .and_return([ no_summary, double(success?: true, exitstatus: 0) ])
      expect { subject.call }.to raise_error(ProposerService::Error, /missing 'summary'/)
    end

    it "logs warning when Kaggle leaderboard fails" do
      allow(Open3).to receive(:capture2)
        .with(described_class::KAGGLE_BIN, "competitions", "leaderboard", "house-prices", "--show")
        .and_return([ "403 Forbidden", double(success?: false) ])
      subject.call
      expect(logger).to have_received(:warn).with(/Kaggle leaderboard command failed/)
    end
  end

  describe "#filter_submissions" do
    let(:service) { described_class.new(competition, logger: logger) }

    let!(:exp1) { Experiment.create!(kaggle_competition: competition, status: "completed", summary: "exp1") }
    let!(:exp2) { Experiment.create!(kaggle_competition: competition, status: "completed", summary: "exp2") }

    let(:deleted_id) { "aabbccddeeff00112233aabb" }

    # Real Kaggle CLI output format (captured from `kaggle competitions submissions`)
    let(:raw_submissions) do
      <<~OUTPUT.chomp
        fileName                                 date                        description                                        status                     publicScore  privateScore
        ---------------------------------------  --------------------------  -------------------------------------------------  -------------------------  -----------  ------------
        submission_#{exp1.id}.csv  2026-03-27 01:46:32.897000  Experiment #{exp1.id} - CV 0.124308  SubmissionStatus.COMPLETE  0.12310
        submission_#{deleted_id}.csv  2026-03-26 17:14:36.503000  Experiment #{deleted_id} - CV 0.121164  SubmissionStatus.COMPLETE  0.12505
        submission_#{exp2.id}.csv  2026-03-26 14:45:38.873000  Experiment #{exp2.id} - CV 0.123837  SubmissionStatus.COMPLETE  0.12287
      OUTPUT
    end

    it "keeps header and separator lines" do
      result = service.send(:filter_submissions, raw_submissions)
      expect(result).to include("fileName")
      expect(result).to include("-------")
    end

    it "keeps submissions for current experiments" do
      result = service.send(:filter_submissions, raw_submissions)
      expect(result).to include("submission_#{exp1.id}.csv")
      expect(result).to include("submission_#{exp2.id}.csv")
    end

    it "removes submissions for deleted experiments" do
      result = service.send(:filter_submissions, raw_submissions)
      expect(result).not_to include(deleted_id)
    end

    it "strips all submission lines when no experiments exist" do
      competition.experiments.destroy_all
      result = service.send(:filter_submissions, raw_submissions)
      expect(result).to include("fileName")
      expect(result).to include("-------")
      expect(result).not_to include("submission_")
    end

    it "keeps lines that do not match the submission filename pattern" do
      raw_with_extra = raw_submissions + "\nSome other info line"
      result = service.send(:filter_submissions, raw_with_extra)
      expect(result).to include("Some other info line")
    end

    it "handles empty input" do
      result = service.send(:filter_submissions, "")
      expect(result).to eq("")
    end
  end
end
