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

      it "includes feature space in suggested transforms" do
        prompt = subject.build
        expect(prompt).to include("GrLivArea")
      end

      it "shows (not available) when no available_columns" do
        prompt = subject.build
        expect(prompt).to include("(not available)")
      end
    end

    context "with invalid feature_space JSON" do
      let(:feature_space) { "not valid json {{{" }

      it "surfaces error in available columns" do
        prompt = subject.build
        expect(prompt).to include("feature_space JSON was invalid")
      end

      it "surfaces error in suggested transforms" do
        prompt = subject.build
        expect(prompt).to include("feature_space JSON was invalid")
      end

      it "still produces a prompt with no unresolved placeholders" do
        prompt = subject.build
        expect(prompt).not_to match(/\{\{[a-z_]+\}\}/)
      end
    end

    context "with available_columns in feature_space" do
      let(:feature_space) { '{"available_columns": ["col_a", "col_b"], "polynomial": ["col_a"]}' }

      it "renders available columns" do
        prompt = subject.build
        expect(prompt).to include("col_a, col_b")
      end

      it "excludes available_columns from suggested transforms" do
        prompt = subject.build
        expect(prompt).not_to match(/"available_columns"/)
      end
    end

    context "with many available_columns" do
      let(:cols) { (1..250).map { |i| "col_#{i}" } }
      let(:feature_space) { { "available_columns" => cols }.to_json }

      it "truncates to MAX_DISPLAYED_COLUMNS with count" do
        prompt = subject.build
        expect(prompt).to include("col_200")
        expect(prompt).not_to include("col_201,")
        expect(prompt).to include("50 more")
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

      it "includes submitted experiments in calibration when 3+ have LB scores" do
        create_experiment(results: { "cv_score" => 0.18 }, summary: "third lb", created_at: 20.minutes.ago, kaggle_public_score: 0.19)

        prompt = described_class.new(
          competition: competition, limits: limits,
          feature_space: feature_space, leaderboard: leaderboard, submissions: submissions
        ).build
        expect(prompt).to include("CV-LB CALIBRATION")
        expect(prompt).to include("CV 0.15")
        expect(prompt).to include("LB 0.16")
      end
    end

    context "CV-LB calibration" do
      it "omits section when fewer than 3 submissions have both CV and LB" do
        create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: 0.12, summary: "sub1", created_at: 2.hours.ago)
        create_experiment(results: { "cv_score" => 0.11 }, summary: "no lb", created_at: 1.hour.ago)

        prompt = subject.build
        expect(prompt).not_to include("CV-LB CALIBRATION")
      end

      it "shows anti-correlation warning when r < -0.3" do
        # Anti-correlated: lower CV → higher LB
        create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: 0.15, summary: "a", created_at: 5.hours.ago)
        create_experiment(results: { "cv_score" => 0.12 }, kaggle_public_score: 0.13, summary: "b", created_at: 4.hours.ago)
        create_experiment(results: { "cv_score" => 0.14 }, kaggle_public_score: 0.11, summary: "c", created_at: 3.hours.ago)
        create_experiment(results: { "cv_score" => 0.16 }, kaggle_public_score: 0.09, summary: "d", created_at: 2.hours.ago)

        prompt = subject.build
        expect(prompt).to include("ANTI-CORRELATED")
        expect(prompt).to include("CV-LB CALIBRATION")
      end

      it "shows positive correlation message when r > 0.3" do
        # Positively correlated: lower CV → lower LB (both lower is better)
        create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: 0.11, summary: "a", created_at: 4.hours.ago)
        create_experiment(results: { "cv_score" => 0.12 }, kaggle_public_score: 0.13, summary: "b", created_at: 3.hours.ago)
        create_experiment(results: { "cv_score" => 0.14 }, kaggle_public_score: 0.15, summary: "c", created_at: 2.hours.ago)
        create_experiment(results: { "cv_score" => 0.16 }, kaggle_public_score: 0.17, summary: "d", created_at: 1.hour.ago)

        prompt = subject.build
        expect(prompt).to include("positively correlated")
      end

      it "includes submitted experiments sorted by LB inside calibration" do
        create_experiment(results: { "cv_score" => 0.10 }, kaggle_public_score: 0.11, summary: "a", created_at: 4.hours.ago)
        create_experiment(results: { "cv_score" => 0.12 }, kaggle_public_score: 0.13, summary: "b", created_at: 3.hours.ago)
        create_experiment(results: { "cv_score" => 0.14 }, kaggle_public_score: 0.15, summary: "c", created_at: 2.hours.ago)

        prompt = subject.build
        expect(prompt).to include("Submitted experiments (CV → LB):")
        # Should be sorted by LB (lower is better): 0.11, 0.13, 0.15
        lines = prompt.lines.select { |l| l.match?(/^- #\d+ CV/) }
        lbs = lines.map { |l| l[/LB (\S+)/, 1].to_f }
        expect(lbs).to eq(lbs.sort)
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
        expect(prompt).to include("GAP DETECTED")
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
        expect(prompt).not_to include("GAP DETECTED")
      end

      it "does not trigger when best CV and LB are the same experiment" do
        create_experiment(
          results: { "cv_score" => 0.10 }, summary: "overall best",
          kaggle_public_score: 0.12, created_at: 1.hour.ago
        )

        prompt = subject.build
        expect(prompt).not_to include("GAP DETECTED")
      end
    end

    context "submissions remaining" do
      it "shows 5 when no submissions today" do
        prompt = subject.build
        expect(prompt).to include("Kaggle submissions remaining today: 5")
      end

      it "decrements for submissions today (UTC)" do
        create_experiment(
          results: { "cv_score" => 0.10 }, summary: "sub1",
          submitted_at: Time.now.utc, created_at: 2.hours.ago
        )
        create_experiment(
          results: { "cv_score" => 0.11 }, summary: "sub2",
          submitted_at: Time.now.utc, created_at: 1.hour.ago
        )
        prompt = subject.build
        expect(prompt).to include("Kaggle submissions remaining today: 3")
      end

      it "does not count submissions from yesterday" do
        create_experiment(
          results: { "cv_score" => 0.10 }, summary: "old",
          submitted_at: 1.day.ago.utc, created_at: 2.days.ago
        )
        prompt = subject.build
        expect(prompt).to include("Kaggle submissions remaining today: 5")
      end
    end

    context "submit field in prompt" do
      it "includes submit instruction text" do
        prompt = subject.build
        expect(prompt).to include('"submit": true')
        expect(prompt).to include("LB validation")
      end
    end

    context "lessons learned" do
      it "omits section when failed_directions is nil" do
        prompt = subject.build
        expect(prompt).not_to include("Lessons Learned")
      end

      it "omits section when failed_directions is empty" do
        competition.update!(failed_directions: [])
        prompt = subject.build
        expect(prompt).not_to include("Lessons Learned")
      end

      it "injects failed directions into the prompt" do
        competition.update!(failed_directions: [
          "**Tree-based:**\n- Aggressive depth tuning caused overfitting",
          "**Linear:**\n- Ridge with high alpha underfit the data"
        ])
        prompt = subject.build
        expect(prompt).to include("Lessons Learned from the Current Plateau")
        expect(prompt).to include("Aggressive depth tuning caused overfitting")
        expect(prompt).to include("Ridge with high alpha underfit the data")
        expect(prompt).to include("Do NOT repeat these strategies")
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
