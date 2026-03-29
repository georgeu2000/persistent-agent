require "rails_helper"

RSpec.describe CompetitionSummary do
  let(:competition) do
    KaggleCompetition.create!(
      name: "House Prices",
      slug: "house-prices",
      metric: "RMSE",
      higher_is_better: false
    )
  end

  def create_experiment(attrs = {})
    defaults = { kaggle_competition: competition, status: "completed" }
    Experiment.create!(defaults.merge(attrs))
  end

  describe "with no experiments" do
    subject { described_class.new(competition) }

    it "returns zero counts" do
      expect(subject.experiments_count).to eq(0)
      expect(subject.best_cv).to be_nil
      expect(subject.best_cv_experiment).to be_nil
      expect(subject.best_lb).to be_nil
      expect(subject.cv_lb_gap).to be_nil
      expect(subject.no_improvement_for).to eq(0)
      expect(subject.top_by_cv(5)).to eq([])
      expect(subject.blocker).to be_nil
    end
  end

  describe "lower is better" do
    subject { described_class.new(competition) }

    before do
      # Create experiments in chronological order with small time gaps
      @e1 = create_experiment(results: { "cv_score" => 0.20 }, summary: "baseline", created_at: 1.hour.ago)
      @e2 = create_experiment(results: { "cv_score" => 0.15 }, summary: "tuned", created_at: 50.minutes.ago, kaggle_public_score: 0.16)
      @e3 = create_experiment(results: { "cv_score" => 0.12 }, summary: "best model", created_at: 40.minutes.ago, kaggle_public_score: 0.13)
      @e4 = create_experiment(results: { "cv_score" => 0.14 }, summary: "regression", created_at: 30.minutes.ago)
      @e5 = create_experiment(status: "failed", created_at: 20.minutes.ago)
    end

    it "counts only completed experiments with cv_score" do
      expect(subject.experiments_count).to eq(4)
    end

    it "finds best CV (lowest)" do
      expect(subject.best_cv).to eq(0.12)
      expect(subject.best_cv_experiment).to eq(@e3)
      expect(subject.best_cv_number).to eq(3)
    end

    it "finds best LB (lowest)" do
      expect(subject.best_lb).to eq(0.13)
      expect(subject.best_lb_experiment).to eq(@e3)
      expect(subject.best_lb_number).to eq(3)
    end

    it "computes cv_lb_gap" do
      expect(subject.cv_lb_gap).to be_within(0.0001).of(0.01)
    end

    it "computes no_improvement_for" do
      # Improvements at e1, e2, e3. e4 is after last improvement => 1
      expect(subject.no_improvement_for).to eq(1)
    end

    it "returns top_by_cv sorted ascending (best first for lower_is_better)" do
      top = subject.top_by_cv(3)
      expect(top.size).to eq(3)
      expect(top[0][:cv]).to eq(0.12)
      expect(top[0][:number]).to eq(3)
      expect(top[0][:summary]).to eq("best model")
      expect(top[1][:cv]).to eq(0.14)
      expect(top[2][:cv]).to eq(0.15)
      expect(top[2][:lb]).to eq(0.16)
    end

    it "returns nil blocker when last experiment is non-completed" do
      # Last experiment is @e5 (failed), so blocker is nil
      expect(subject.blocker).to be_nil
    end

    it "returns blocker when last completed experiment is much worse" do
      create_experiment(results: { "cv_score" => 0.50 }, summary: "terrible", created_at: 10.minutes.ago)
      # 0.50 > 0.12 * 1.05 = 0.126 => blocker
      summary = described_class.new(competition)
      expect(summary.blocker).to eq("terrible")
    end

    it "includes all fields in as_json" do
      json = subject.as_json
      expect(json[:competition_name]).to eq("House Prices")
      expect(json[:metric]).to eq("RMSE")
      expect(json[:higher_is_better]).to eq(false)
      expect(json[:experiments_count]).to eq(4)
      expect(json[:best_cv]).to eq(0.12)
      expect(json[:best_cv_number]).to eq(3)
      expect(json[:top_by_cv]).to be_an(Array)
      expect(json[:blocker]).to be_nil
    end
  end

  describe "higher is better" do
    let(:competition) do
      KaggleCompetition.create!(
        name: "Titanic",
        slug: "titanic",
        metric: "AUC",
        higher_is_better: true
      )
    end

    subject { described_class.new(competition) }

    before do
      @e1 = create_experiment(results: { "cv_score" => 0.80 }, summary: "baseline", created_at: 1.hour.ago)
      @e2 = create_experiment(results: { "cv_score" => 0.85 }, summary: "better", created_at: 50.minutes.ago, kaggle_public_score: 0.83)
      @e3 = create_experiment(results: { "cv_score" => 0.90 }, summary: "best", created_at: 40.minutes.ago, kaggle_public_score: 0.88)
      @e4 = create_experiment(results: { "cv_score" => 0.87 }, summary: "worse", created_at: 30.minutes.ago)
    end

    it "finds best CV (highest)" do
      expect(subject.best_cv).to eq(0.90)
      expect(subject.best_cv_number).to eq(3)
    end

    it "finds best LB (highest)" do
      expect(subject.best_lb).to eq(0.88)
    end

    it "computes no_improvement_for" do
      expect(subject.no_improvement_for).to eq(1)
    end

    it "top_by_cv returns descending" do
      top = subject.top_by_cv(2)
      expect(top[0][:cv]).to eq(0.90)
      expect(top[1][:cv]).to eq(0.87)
    end

    it "detects blocker when score < best * 0.95" do
      # e4 = 0.87, best = 0.90, threshold = 0.855. 0.87 > 0.855 => no blocker
      expect(subject.blocker).to be_nil
    end

    it "detects blocker for significantly worse score" do
      create_experiment(results: { "cv_score" => 0.70 }, summary: "terrible", created_at: 10.minutes.ago)
      # 0.70 < 0.90 * 0.95 = 0.855 => blocker
      summary = described_class.new(competition)
      expect(summary.blocker).to eq("terrible")
    end
  end

  describe "experiment numbering" do
    subject { described_class.new(competition) }

    it "numbers all experiments (including non-completed) chronologically" do
      create_experiment(status: "failed", created_at: 3.hours.ago)
      create_experiment(results: { "cv_score" => 0.15 }, summary: "good", created_at: 2.hours.ago)
      create_experiment(status: "pending", created_at: 1.hour.ago)
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best", created_at: 30.minutes.ago)

      expect(subject.best_cv_number).to eq(4) # 4th experiment overall
      top = subject.top_by_cv(2)
      expect(top[0][:number]).to eq(4)
      expect(top[1][:number]).to eq(2)
    end
  end

  describe "unified no_improvement_for (CV + LB)" do
    subject { described_class.new(competition) }

    it "resets to 0 when latest experiment sets a new best LB" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best cv", created_at: 3.hours.ago)
      create_experiment(results: { "cv_score" => 0.20 }, summary: "worse cv", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.25 }, kaggle_public_score: 0.09, summary: "new lb best", created_at: 1.hour.ago)

      expect(subject.no_improvement_for).to eq(0)
    end

    it "counts from the most recent LB improvement" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best cv", created_at: 4.hours.ago)
      create_experiment(results: { "cv_score" => 0.20 }, kaggle_public_score: 0.08, summary: "lb best", created_at: 3.hours.ago)
      create_experiment(results: { "cv_score" => 0.25 }, summary: "stale 1", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.30 }, summary: "stale 2", created_at: 1.hour.ago)

      expect(subject.no_improvement_for).to eq(2)
    end

    it "handles nil LB scores safely" do
      create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: nil, summary: "cv only", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.20 }, kaggle_public_score: nil, summary: "worse", created_at: 1.hour.ago)

      expect(subject.no_improvement_for).to eq(1)
    end
  end

  describe "#plateau_runs" do
    subject { described_class.new(competition) }

    it "returns empty when no experiments" do
      expect(subject.plateau_runs).to eq([])
    end

    it "returns empty when best CV is the last experiment" do
      create_experiment(results: { "cv_score" => 0.20 }, summary: "first", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best", created_at: 1.hour.ago)
      expect(subject.plateau_runs).to eq([])
    end

    it "returns experiments after the last improvement" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best", created_at: 3.hours.ago)
      create_experiment(results: { "cv_score" => 0.15 }, summary: "worse1", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.18 }, summary: "worse2", created_at: 1.hour.ago)

      runs = subject.plateau_runs
      expect(runs.map(&:summary)).to eq(%w[worse1 worse2])
    end

    it "resets plateau when LB improves" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best cv", created_at: 4.hours.ago)
      create_experiment(results: { "cv_score" => 0.20 }, summary: "worse1", created_at: 3.hours.ago)
      create_experiment(results: { "cv_score" => 0.25 }, kaggle_public_score: 0.08, summary: "lb best", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.30 }, summary: "after lb", created_at: 1.hour.ago)

      runs = subject.plateau_runs
      expect(runs.map(&:summary)).to eq([ "after lb" ])
    end

    it "caps at 20 most recent" do
      create_experiment(results: { "cv_score" => 0.05 }, summary: "best", created_at: 25.hours.ago)
      25.times do |i|
        create_experiment(results: { "cv_score" => 0.20 }, summary: "stale_#{i}", created_at: (24 - i).hours.ago)
      end

      runs = subject.plateau_runs
      expect(runs.size).to eq(20)
      expect(runs.first.summary).to eq("stale_5")
    end

    it "excludes failed experiments" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "best", created_at: 3.hours.ago)
      create_experiment(status: "failed", summary: "failed", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.15 }, summary: "worse", created_at: 1.hour.ago)

      runs = subject.plateau_runs
      expect(runs.map(&:summary)).to eq([ "worse" ])
    end
  end

  describe "blocker with last experiment being non-completed" do
    subject { described_class.new(competition) }

    it "returns nil when last experiment is not completed" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "good", created_at: 2.hours.ago)
      create_experiment(status: "pending", created_at: 1.hour.ago)

      expect(subject.blocker).to be_nil
    end
  end

  describe "cv_lb_gap" do
    subject { described_class.new(competition) }

    it "returns nil when no LB score exists" do
      create_experiment(results: { "cv_score" => 0.10 }, created_at: 1.hour.ago)
      expect(subject.cv_lb_gap).to be_nil
    end
  end

  describe "top_by_lb" do
    subject { described_class.new(competition) }

    it "returns empty when no LB scores" do
      create_experiment(results: { "cv_score" => 0.10 }, created_at: 1.hour.ago)
      expect(subject.top_by_lb(5)).to eq([])
    end

    it "returns sorted by LB (lower is better)" do
      create_experiment(results: { "cv_score" => 0.20 }, kaggle_public_score: 0.22, summary: "a", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.15 }, kaggle_public_score: 0.14, summary: "b", created_at: 1.hour.ago)
      create_experiment(results: { "cv_score" => 0.18 }, kaggle_public_score: 0.19, summary: "c", created_at: 30.minutes.ago)

      top = subject.top_by_lb(2)
      expect(top.size).to eq(2)
      expect(top[0][:lb]).to eq(0.14)
      expect(top[1][:lb]).to eq(0.19)
    end

    it "includes LB-only experiments (no CV score)" do
      create_experiment(results: {}, kaggle_public_score: 0.11, summary: "lb only", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.15 }, kaggle_public_score: 0.14, summary: "both", created_at: 1.hour.ago)

      top = subject.top_by_lb(5)
      expect(top.size).to eq(2)
      expect(top[0][:lb]).to eq(0.11)
      expect(top[0][:summary]).to eq("lb only")
    end
  end

  describe "top_by_lb higher is better" do
    let(:competition) do
      KaggleCompetition.create!(name: "Titanic", slug: "titanic-lb", metric: "AUC", higher_is_better: true)
    end
    subject { described_class.new(competition) }

    it "returns sorted descending" do
      create_experiment(results: { "cv_score" => 0.80 }, kaggle_public_score: 0.78, summary: "a", created_at: 2.hours.ago)
      create_experiment(results: { "cv_score" => 0.90 }, kaggle_public_score: 0.88, summary: "b", created_at: 1.hour.ago)

      top = subject.top_by_lb(2)
      expect(top[0][:lb]).to eq(0.88)
      expect(top[1][:lb]).to eq(0.78)
    end
  end

  describe "best_experiment_with_score" do
    subject { described_class.new(competition) }

    it "returns nil pair when no experiments" do
      exp, score = subject.best_experiment_with_score
      expect(exp).to be_nil
      expect(score).to eq("n/a")
    end

    it "prefers LB over CV" do
      create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: 0.12, summary: "has lb", created_at: 1.hour.ago)
      exp, score = subject.best_experiment_with_score
      expect(exp.summary).to eq("has lb")
      expect(score).to include("LB")
    end

    it "falls back to CV when no LB" do
      create_experiment(results: { "cv_score" => 0.10 }, summary: "cv only", created_at: 1.hour.ago)
      exp, score = subject.best_experiment_with_score
      expect(exp.summary).to eq("cv only")
      expect(score).to include("CV")
    end

    it "finds best LB from LB-only experiment (no CV)" do
      create_experiment(results: {}, kaggle_public_score: 0.09, summary: "lb only", created_at: 1.hour.ago)
      exp, score = subject.best_experiment_with_score
      expect(exp.summary).to eq("lb only")
      expect(score).to include("LB")
    end
  end
end
