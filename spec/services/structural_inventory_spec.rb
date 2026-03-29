require "rails_helper"

RSpec.describe StructuralInventory do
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

  describe ".call" do
    it "returns empty string when no experiments" do
      expect(described_class.call(competition)).to eq("")
    end

    it "includes header with experiment count" do
      create_experiment(config: { "model" => "lightgbm" }, results: { "cv_score" => 0.12 }, created_at: 1.hour.ago)

      result = described_class.call(competition)
      expect(result).to include("STRUCTURAL INVENTORY")
      expect(result).to include("1 experiments")
    end

    context "architecture classification" do
      it "classifies single models" do
        create_experiment(config: { "model" => "lightgbm" }, results: { "cv_score" => 0.12 }, created_at: 1.hour.ago)

        result = described_class.call(competition)
        expect(result).to include("Single model: 1")
      end

      it "classifies stacking with base model count" do
        create_experiment(
          config: {
            "model" => "stacking",
            "base_models" => [
              { "model" => "ridge" },
              { "model" => "knn" },
              { "model" => "catboost" }
            ],
            "meta_model" => { "model" => "ridge", "alpha" => 1.0 }
          },
          results: { "cv_score" => 0.12 },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("Stacking (3 base")
      end

      it "classifies ensemble with model count" do
        create_experiment(
          config: {
            "model" => "ensemble",
            "models" => [
              { "model" => "ridge" },
              { "model" => "knn" }
            ],
            "weights" => [ 0.5, 0.5 ]
          },
          results: { "cv_score" => 0.12 },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("Weighted ensemble (2 models)")
      end
    end

    context "base model combinations" do
      it "groups by sorted model set" do
        2.times do |i|
          create_experiment(
            config: {
              "model" => "stacking",
              "base_models" => [
                { "model" => "knn", "n_neighbors" => 10 + i * 5 },
                { "model" => "ridge" },
                { "model" => "catboost" }
              ],
              "meta_model" => { "model" => "ridge" }
            },
            results: { "cv_score" => 0.12 },
            created_at: (2 - i).hours.ago
          )
        end

        result = described_class.call(competition)
        expect(result).to include("{catboost, knn, ridge}: 2 experiments")
      end

      it "includes best LB score" do
        create_experiment(
          config: {
            "model" => "stacking",
            "base_models" => [ { "model" => "ridge" }, { "model" => "knn" }, { "model" => "catboost" } ],
            "meta_model" => { "model" => "ridge" }
          },
          results: { "cv_score" => 0.12 },
          kaggle_public_score: 0.122,
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("best LB: 0.122")
      end
    end

    context "meta-learner classification" do
      it "shows meta-learner types with regularization bucket" do
        create_experiment(
          config: {
            "model" => "stacking",
            "base_models" => [ { "model" => "ridge" }, { "model" => "knn" }, { "model" => "catboost" } ],
            "meta_model" => { "model" => "ridge", "alpha" => 10.0 }
          },
          results: { "cv_score" => 0.12 },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("ridge: 1 experiment")
        expect(result).to include("regularization: high")
      end
    end

    context "feature engineering summary" do
      it "summarizes feature engineering dimensions" do
        create_experiment(
          config: {
            "model" => "lightgbm",
            "features" => {
              "log_transform" => %w[LotArea GrLivArea],
              "interactions" => [ %w[OverallQual GrLivArea] ],
              "target_encode" => %w[Neighborhood MSZoning],
              "imputation" => "knn",
              "combine_train_test" => true,
              "outlier_filter" => "GrLivArea < 4000",
              "post_process" => { "clip" => [ 10.7, 13.3 ] }
            }
          },
          results: { "cv_score" => 0.12 },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("Log transforms:")
        expect(result).to include("Imputation: knn (1)")
        expect(result).to include("combine_train_test: true (1)")
        expect(result).to include("outlier_filter: used in 1")
        expect(result).to include("Clip:")
      end
    end

    context "CV fold count" do
      it "shows fold count distribution" do
        create_experiment(config: { "model" => "lightgbm", "n_folds" => 5 }, results: { "cv_score" => 0.12 }, created_at: 2.hours.ago)
        create_experiment(config: { "model" => "lightgbm", "n_folds" => 3 }, results: { "cv_score" => 0.13 }, created_at: 1.hour.ago)

        result = described_class.call(competition)
        expect(result).to include("CV fold counts tried:")
        expect(result).to include("3-fold: 1 experiments")
        expect(result).to include("5-fold: 1 experiments")
      end

      it "defaults to 3 when n_folds not specified" do
        create_experiment(config: { "model" => "lightgbm" }, results: { "cv_score" => 0.12 }, created_at: 1.hour.ago)

        result = described_class.call(competition)
        expect(result).to include("3-fold: 1 experiments")
      end
    end

    context "untried directions" do
      it "lists models never used" do
        create_experiment(config: { "model" => "lightgbm" }, results: { "cv_score" => 0.12 }, created_at: 1.hour.ago)

        result = described_class.call(competition)
        expect(result).to include("UNTRIED")
        expect(result).to include("Models never used")

        # Extract the "never used" list (lines between "Models never used" and the next section)
        never_used_lines = result.lines
          .drop_while { |l| !l.include?("Models never used") }
          .drop(1)
          .take_while { |l| l.start_with?("  - ") }
          .map(&:strip)

        expect(never_used_lines).not_to include("- lightgbm")
        expect(never_used_lines).to include("- svm")
      end

      it "suggests untried 3-model combos" do
        # Use one combo, others should appear as untried
        create_experiment(
          config: {
            "model" => "stacking",
            "base_models" => [ { "model" => "ridge" }, { "model" => "knn" }, { "model" => "catboost" } ],
            "meta_model" => { "model" => "ridge" }
          },
          results: { "cv_score" => 0.12 },
          created_at: 1.hour.ago
        )

        result = described_class.call(competition)
        expect(result).to include("3-model stacking combinations never tried")
      end
    end

    context "excludes non-completed experiments" do
      it "only counts completed experiments" do
        create_experiment(config: { "model" => "lightgbm" }, results: { "cv_score" => 0.12 }, created_at: 2.hours.ago)
        create_experiment(config: { "model" => "xgboost" }, status: "failed", created_at: 1.hour.ago)
        create_experiment(config: { "model" => "catboost" }, status: "pending", created_at: 30.minutes.ago)

        result = described_class.call(competition)
        expect(result).to include("1 experiments")
        # Only lightgbm should appear in the architectures section
        expect(result).to include("Single model: 1")
      end
    end
  end
end
