require "rails_helper"

RSpec.describe AnalyzePlateau do
  let(:competition) do
    KaggleCompetition.create!(
      name: "House Prices",
      slug: "house-prices",
      metric: "RMSE",
      higher_is_better: false
    )
  end

  let(:logger) { instance_double(Logger, info: nil, warn: nil, error: nil) }

  def create_experiment(attrs = {})
    defaults = { kaggle_competition: competition, status: "completed" }
    Experiment.create!(defaults.merge(attrs))
  end

  describe ".call" do
    context "when stagnant_count is not a multiple of 5" do
      it "does nothing" do
        create_experiment(results: { "cv_score" => 0.10 }, config: { "model" => "lightgbm" }, summary: "best", created_at: 10.hours.ago)
        3.times do |i|
          create_experiment(results: { "cv_score" => 0.20 }, config: { "model" => "lightgbm" }, summary: "stale #{i}", created_at: (9 - i).hours.ago)
        end

        described_class.call(competition, logger: logger)
        expect(competition.reload.failed_directions).to be_nil
      end
    end

    context "when stagnant_count is a multiple of 5 but fewer than MIN_FAILURES_PER_GROUP per group" do
      it "does not update failed_directions" do
        create_experiment(results: { "cv_score" => 0.10 }, config: { "model" => "lightgbm" }, summary: "best", created_at: 10.hours.ago)
        # 5 stagnant runs but split across groups: 3 tree + 2 linear = no group hits MIN_FAILURES_PER_GROUP
        3.times do |i|
          create_experiment(results: { "cv_score" => 0.20 }, config: { "model" => "lightgbm" }, summary: "tree #{i}", reasoning: "tried trees", created_at: (9 - i).hours.ago)
        end
        2.times do |i|
          create_experiment(results: { "cv_score" => 0.20 }, config: { "model" => "ridge" }, summary: "linear #{i}", reasoning: "tried linear", created_at: (6 - i).hours.ago)
        end

        described_class.call(competition, logger: logger)
        expect(competition.reload.failed_directions).to be_nil
      end
    end

    context "when stagnant_count is 5 and a group has >= 5 failures" do
      before do
        create_experiment(results: { "cv_score" => 0.10 }, config: { "model" => "lightgbm" }, summary: "best", created_at: 20.hours.ago)
        5.times do |i|
          create_experiment(
            results: { "cv_score" => 0.20 },
            config: { "model" => "xgboost" },
            summary: "xgb attempt #{i}",
            reasoning: "tried deeper trees with more leaves",
            created_at: (19 - i).hours.ago
          )
        end

        allow(Open3).to receive(:capture2)
          .with("claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6", "--max-turns", "1", stdin_data: anything)
          .and_return([ "- Tree-based boosting with aggressive depth produced overfitting without CV improvement", double(success?: true) ])
      end

      it "stores failed_directions on the competition" do
        described_class.call(competition, logger: logger)
        directions = competition.reload.failed_directions
        expect(directions).to be_an(Array)
        expect(directions.size).to eq(1)
        expect(directions.first).to include("Tree-based")
      end

      it "calls the LLM with Sonnet" do
        described_class.call(competition, logger: logger)
        expect(Open3).to have_received(:capture2)
          .with("claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6", "--max-turns", "1", stdin_data: anything)
      end
    end

    context "when LLM call fails" do
      before do
        create_experiment(results: { "cv_score" => 0.10 }, config: { "model" => "lightgbm" }, summary: "best", created_at: 20.hours.ago)
        5.times do |i|
          create_experiment(
            results: { "cv_score" => 0.20 },
            config: { "model" => "xgboost" },
            summary: "xgb #{i}",
            reasoning: "failed attempt",
            created_at: (19 - i).hours.ago
          )
        end

        allow(Open3).to receive(:capture2)
          .with("claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6", "--max-turns", "1", stdin_data: anything)
          .and_return([ "error", double(success?: false, exitstatus: 1) ])
      end

      it "logs warning but does not raise" do
        expect { described_class.call(competition, logger: logger) }.not_to raise_error
        expect(logger).to have_received(:warn).with(/LLM call failed/)
      end

      it "does not update failed_directions" do
        described_class.call(competition, logger: logger)
        expect(competition.reload.failed_directions).to be_nil
      end
    end

    context "when an unexpected error occurs" do
      it "rescues and logs the error" do
        allow(CompetitionSummary).to receive(:new).and_raise(RuntimeError, "unexpected boom")
        expect { described_class.call(competition, logger: logger) }.not_to raise_error
        expect(logger).to have_received(:error).with(/unexpected boom/)
      end
    end
  end

  describe "meta-learner failure detection" do
    def stacking_config(meta_model: "ridge", alpha: 1.0)
      {
        "model" => "stacking",
        "base_models" => [ { "model" => "ridge" }, { "model" => "knn" }, { "model" => "catboost" } ],
        "meta_model" => { "model" => meta_model, "alpha" => alpha }
      }
    end

    it "detects when non-Ridge meta-learners are consistently worse" do
      # Ridge experiments with good CV
      5.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "ridge"),
          results: { "cv_score" => 0.12 },
          summary: "ridge meta #{i}",
          created_at: (20 - i).hours.ago
        )
      end
      # Non-Ridge experiments with bad CV (>3% worse)
      3.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "lightgbm"),
          results: { "cv_score" => 0.15 },
          summary: "lgb meta #{i}",
          created_at: (15 - i).hours.ago
        )
      end
      # Pad to get no_improvement_for = 10 (multiple of 5)
      # Best CV is 0.12 (first ridge exp). 4 ridge + 3 lgb = 7 stagnant so far. Need 3 more.
      3.times do |i|
        create_experiment(
          config: { "model" => "lightgbm" },
          results: { "cv_score" => 0.20 },
          summary: "stale #{i}",
          created_at: (12 - i).hours.ago
        )
      end

      # Stub the LLM call for group analysis
      allow(Open3).to receive(:capture2)
        .with("claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6", "--max-turns", "1", stdin_data: anything)
        .and_return([ "- Some analysis", double(success?: true) ])

      described_class.call(competition, logger: logger)
      directions = competition.reload.failed_directions

      expect(directions).to be_an(Array)
      meta_lesson = directions.find { |d| d.include?("Meta-learner") }
      expect(meta_lesson).to be_present
      expect(meta_lesson).to include("lightgbm")
      expect(meta_lesson).to include("ridge")
      expect(meta_lesson).to include("consistently worse")
      expect(meta_lesson).to include("load-bearing")
    end

    it "does not trigger with fewer than 3 non-Ridge experiments" do
      5.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "ridge"),
          results: { "cv_score" => 0.12 },
          summary: "ridge #{i}",
          created_at: (10 - i).hours.ago
        )
      end
      2.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "lightgbm"),
          results: { "cv_score" => 0.15 },
          summary: "lgb #{i}",
          created_at: (5 - i).hours.ago
        )
      end

      service = described_class.new(competition, logger: logger)
      result = service.send(:detect_meta_learner_failure)
      expect(result).to be_nil
    end

    it "does not trigger when non-Ridge is within threshold" do
      5.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "ridge"),
          results: { "cv_score" => 0.12 },
          summary: "ridge #{i}",
          created_at: (10 - i).hours.ago
        )
      end
      3.times do |i|
        create_experiment(
          config: stacking_config(meta_model: "lightgbm"),
          results: { "cv_score" => 0.121 }, # only 0.8% worse, below 3% threshold
          summary: "lgb #{i}",
          created_at: (5 - i).hours.ago
        )
      end

      service = described_class.new(competition, logger: logger)
      result = service.send(:detect_meta_learner_failure)
      expect(result).to be_nil
    end
  end

  describe "model grouping" do
    it "groups ensemble/stacking models together" do
      create_experiment(results: { "cv_score" => 0.10 }, config: { "model" => "lightgbm" }, summary: "best", created_at: 20.hours.ago)

      3.times do |i|
        create_experiment(results: { "cv_score" => 0.20 }, config: { "model" => "ensemble" }, summary: "ens #{i}", reasoning: "ensemble attempt", created_at: (19 - i).hours.ago)
      end
      3.times do |i|
        create_experiment(results: { "cv_score" => 0.20 }, config: { "model" => "stacking" }, summary: "stack #{i}", reasoning: "stacking attempt", created_at: (16 - i).hours.ago)
      end

      service = described_class.new(competition, logger: logger)
      summary = CompetitionSummary.new(competition)
      runs = summary.plateau_runs
      grouped = service.send(:group_by_model_type, runs)
      expect(grouped["Ensemble"].size).to eq(6)
    end
  end
end
