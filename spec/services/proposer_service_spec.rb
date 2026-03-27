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
end
