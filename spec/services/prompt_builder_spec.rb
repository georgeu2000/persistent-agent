require "rails_helper"

RSpec.describe PromptBuilder do
  let(:competition) do
    KaggleCompetition.create!(
      name: "House Prices",
      slug: "house-prices",
      metric: "RMSE",
      higher_is_better: false
    )
  end

  let(:limits) { { "max_n_folds" => 5, "max_iterations" => 1000 } }
  let(:feature_space) { '{"log_transformable": ["GrLivArea"]}' }
  let(:leaderboard) { "rank  team  score\n---  ---  ---\n1  top_team  0.10" }
  let(:submissions) { "fileName  date  score\n---  ---  ---\nsub1.csv  2026-01-01  0.15" }

  def create_experiment(attrs = {})
    defaults = { kaggle_competition: competition, status: "completed" }
    Experiment.create!(defaults.merge(attrs))
  end

  subject do
    described_class.new(
      competition: competition,
      limits: limits,
      feature_space: feature_space,
      leaderboard: leaderboard,
      submissions: submissions
    )
  end

  describe "#build" do
    context "with no experiments" do
      it "produces a prompt with no unresolved placeholders" do
        prompt = subject.build
        expect(prompt).not_to match(/\{\{[a-z_]+\}\}/)
      end

      it "contains the competition name" do
        prompt = subject.build
        expect(prompt).to include("House Prices")
      end

      it "contains metric info" do
        prompt = subject.build
        expect(prompt).to include("RMSE")
        expect(prompt).to include("lower is better")
      end

      it "shows None yet for experiments" do
        prompt = subject.build
        expect(prompt).to include("None yet")
      end

      it "includes hard limits" do
        prompt = subject.build
        expect(prompt).to include("max 5")
        expect(prompt).to include("max 1000")
      end

      it "includes feature space" do
        prompt = subject.build
        expect(prompt).to include("GrLivArea")
      end

      it "includes leaderboard" do
        prompt = subject.build
        expect(prompt).to include("top_team")
      end

      it "extracts top LB score from leaderboard" do
        prompt = subject.build
        expect(prompt).to include("0.10")
      end
    end

    context "with experiments" do
      before do
        @e1 = create_experiment(results: { "cv_score" => 0.20 }, summary: "baseline", created_at: 2.hours.ago)
        @e2 = create_experiment(results: { "cv_score" => 0.15 }, summary: "tuned", created_at: 1.hour.ago, kaggle_public_score: 0.16)
        @e3 = create_experiment(results: { "cv_score" => 0.12 }, summary: "best model", created_at: 30.minutes.ago, kaggle_public_score: 0.13, config: { "model" => "lightgbm" })
      end

      it "includes top CV experiments" do
        prompt = subject.build
        expect(prompt).to include("baseline")
        expect(prompt).to include("tuned")
        expect(prompt).to include("best model")
      end

      it "includes best config as JSON" do
        prompt = subject.build
        expect(prompt).to include('"lightgbm"')
      end

      it "includes experiment count" do
        prompt = subject.build
        expect(prompt).to include("3")
      end

      it "includes submitted experiments CV→LB mapping" do
        prompt = subject.build
        expect(prompt).to include("CV 0.15")
        expect(prompt).to include("LB 0.16")
      end
    end

    context "stuck warning" do
      it "triggers at 5+ experiments without improvement" do
        create_experiment(results: { "cv_score" => 0.10 }, summary: "best", created_at: 7.hours.ago)
        6.times do |i|
          create_experiment(results: { "cv_score" => 0.20 }, summary: "stale #{i}", created_at: (6 - i).hours.ago)
        end

        prompt = subject.build
        expect(prompt).to include("fundamentally different")
      end

      it "shows build-on-it when not stuck" do
        create_experiment(results: { "cv_score" => 0.10 }, summary: "ok", created_at: 1.hour.ago)

        prompt = subject.build
        expect(prompt).to include("Build on it")
      end
    end

    context "CV-LB divergence warning" do
      it "triggers when best CV and best LB are different with large gap" do
        # Best CV experiment has bad LB
        create_experiment(
          results: { "cv_score" => 0.08 }, summary: "cv winner",
          kaggle_public_score: 0.20, created_at: 2.hours.ago
        )
        # Best LB experiment has worse CV
        create_experiment(
          results: { "cv_score" => 0.15 }, summary: "lb winner",
          kaggle_public_score: 0.10, created_at: 1.hour.ago
        )

        prompt = subject.build
        expect(prompt).to include("DIVERGING")
        expect(prompt).to include("MANDATORY RULES")
      end

      it "does not trigger when no LB submissions exist" do
        create_experiment(
          results: { "cv_score" => 0.10 }, summary: "cv only",
          created_at: 2.hours.ago
        )
        create_experiment(
          results: { "cv_score" => 0.12 }, summary: "cv only 2",
          created_at: 1.hour.ago
        )

        prompt = subject.build
        expect(prompt).not_to include("DIVERGING")
      end

      it "does not trigger when best CV and LB are the same experiment" do
        create_experiment(
          results: { "cv_score" => 0.10 }, summary: "overall best",
          kaggle_public_score: 0.12, created_at: 1.hour.ago
        )

        prompt = subject.build
        expect(prompt).not_to include("DIVERGING")
      end
    end

    context "higher is better" do
      let(:competition) do
        KaggleCompetition.create!(
          name: "Titanic",
          slug: "titanic",
          metric: "AUC",
          higher_is_better: true
        )
      end

      it "sorts CV experiments descending" do
        create_experiment(results: { "cv_score" => 0.80 }, summary: "low", created_at: 2.hours.ago)
        create_experiment(results: { "cv_score" => 0.95 }, summary: "high", created_at: 1.hour.ago)

        prompt = subject.build
        # "high" should appear before "low" in top5 CV section
        high_pos = prompt.index("high")
        low_pos = prompt.index("low")
        expect(high_pos).to be < low_pos
      end

      it "uses 'higher is better' in metric direction" do
        prompt = subject.build
        expect(prompt).to include("higher is better")
      end
    end
  end
end
