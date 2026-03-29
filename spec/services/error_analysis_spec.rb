require "rails_helper"

RSpec.describe ErrorAnalysis do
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

  # Helper to build a realistic error_analysis hash as Python would produce
  def build_error_analysis(actuals, predictions, feature_values, pop_stats)
    residuals = actuals.zip(predictions).map { |a, p| a - p }
    abs_residuals = residuals.map(&:abs)
    worst_indices = abs_residuals.each_with_index.sort_by { |r, _| -r }.first(20).map(&:last)

    worst_rows = worst_indices.map do |i|
      row = { "actual" => actuals[i], "predicted" => predictions[i], "residual" => residuals[i] }
      feature_values.each { |feat, vals| row[feat] = vals[i] }
      row
    end

    {
      "worst_rows" => worst_rows,
      "population_stats" => pop_stats,
      "top_features" => pop_stats.keys
    }
  end

  describe ".call" do
    it "returns empty string when no experiments" do
      expect(described_class.call(competition)).to eq("")
    end

    it "returns empty string when best experiment has no OOF data" do
      create_experiment(results: { "cv_score" => 0.12 }, created_at: 1.hour.ago)
      expect(described_class.call(competition)).to eq("")
    end

    it "returns empty string when no error_analysis from Python" do
      create_experiment(
        results: {
          "cv_score" => 0.12,
          "oof_predictions" => (1..50).map(&:to_f),
          "oof_actuals" => (1..50).map { |i| i + 0.5 },
          "feature_importances_raw" => { "feat1" => 0.5 }
        },
        created_at: 1.hour.ago
      )
      expect(described_class.call(competition)).to eq("")
    end

    context "with numeric feature patterns" do
      let!(:experiment) do
        n = 100
        actuals = (1..n).map(&:to_f)
        predictions = actuals.map { |a| a > 80 ? a * 0.5 : a + rand(-0.1..0.1) }
        # Feature that clusters high in worst rows
        feat_vals = (1..n).map { |i| i > 80 ? 50.0 : 10.0 }

        pop_stats = {
          "important_feat" => { "type" => "numeric", "mean" => 14.0, "median" => 10.0, "std" => 12.0 },
          "boring_feat" => { "type" => "numeric", "mean" => 5.0, "median" => 5.0, "std" => 1.0 }
        }

        error_data = build_error_analysis(
          actuals, predictions,
          { "important_feat" => feat_vals, "boring_feat" => Array.new(n, 5.0) },
          pop_stats
        )

        create_experiment(
          results: {
            "cv_score" => 0.12,
            "oof_predictions" => predictions,
            "oof_actuals" => actuals,
            "feature_importances_raw" => { "important_feat" => 0.6, "boring_feat" => 0.4 },
            "error_analysis" => error_data
          },
          created_at: 1.hour.ago
        )
      end

      it "generates output with header" do
        result = described_class.call(competition)
        expect(result).to include("ERROR ANALYSIS")
        expect(result).to include("#1")
      end

      it "includes residual summary" do
        result = described_class.call(competition)
        expect(result).to include("MAE:")
        expect(result).to include("Bias:")
      end

      it "detects numeric feature shift in worst rows" do
        result = described_class.call(competition)
        expect(result).to include("important_feat")
        expect(result).to include("worst rows avg")
        expect(result).to include("population avg")
      end

      it "reports no pattern for stable features" do
        result = described_class.call(competition)
        expect(result).to include("boring_feat: no significant shift")
      end

      it "generates feature-driven suggestions" do
        result = described_class.call(competition)
        expect(result).to include("Suggested directions:")
        expect(result).to include("Investigate important_feat")
      end
    end

    context "with categorical feature patterns" do
      let!(:experiment) do
        n = 100
        actuals = (1..n).map(&:to_f)
        predictions = actuals.map { |a| a > 80 ? a * 0.5 : a + 0.1 }
        # Categorical feature where worst rows cluster on one category
        cat_vals = (1..n).map { |i| i > 80 ? "rare_cat" : %w[A B C D].sample }

        pop_stats = {
          "cat_feat" => { "type" => "categorical", "top_category" => "A", "top_frequency" => 0.25, "n_categories" => 5 }
        }

        error_data = build_error_analysis(
          actuals, predictions,
          { "cat_feat" => cat_vals },
          pop_stats
        )

        create_experiment(
          results: {
            "cv_score" => 0.12,
            "oof_predictions" => predictions,
            "oof_actuals" => actuals,
            "feature_importances_raw" => { "cat_feat" => 1.0 },
            "error_analysis" => error_data
          },
          created_at: 1.hour.ago
        )
      end

      it "detects categorical clustering" do
        result = described_class.call(competition)
        expect(result).to include("cat_feat")
        expect(result).to include("rare_cat")
        expect(result).to include("overrepresented")
      end
    end

    context "bias detection" do
      it "detects over-prediction bias" do
        n = 50
        actuals = (1..n).map(&:to_f)
        predictions = actuals.map { |a| a + 5.0 }

        pop_stats = { "x" => { "type" => "numeric", "mean" => 25.0, "median" => 25.0, "std" => 14.0 } }
        error_data = build_error_analysis(actuals, predictions, { "x" => actuals }, pop_stats)

        create_experiment(
          results: {
            "cv_score" => 0.12,
            "oof_predictions" => predictions,
            "oof_actuals" => actuals,
            "feature_importances_raw" => { "x" => 1.0 },
            "error_analysis" => error_data
          },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("too high")
      end
    end

    context "LB experiment preference" do
      it "uses LB experiment over CV experiment" do
        n = 50
        actuals = (1..n).map(&:to_f)
        preds = actuals.map { |a| a + 0.1 }
        pop_stats = { "a" => { "type" => "numeric", "mean" => 25.0, "median" => 25.0, "std" => 14.0 } }
        error_data = build_error_analysis(actuals, preds, { "a" => actuals }, pop_stats)

        create_experiment(
          results: { "cv_score" => 0.10, "oof_predictions" => preds, "oof_actuals" => actuals,
                     "feature_importances_raw" => { "a" => 1.0 }, "error_analysis" => error_data },
          created_at: 2.hours.ago
        )
        create_experiment(
          results: { "cv_score" => 0.15, "oof_predictions" => preds, "oof_actuals" => actuals,
                     "feature_importances_raw" => { "a" => 1.0 }, "error_analysis" => error_data },
          kaggle_public_score: 0.14,
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("LB 0.14")
      end
    end
  end
end
