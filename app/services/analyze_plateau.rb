require "open3"

class AnalyzePlateau
  MODEL_GROUPS = {
    "Tree-based" => %w[lightgbm xgboost catboost random_forest extra_trees hist_gradient_boosting gradient_boosting],
    "Linear" => %w[ridge logistic_regression sgd lda],
    "Neural" => %w[mlp],
    "Instance-based" => %w[knn svm],
    "Probabilistic" => %w[naive_bayes qda],
    "Ensemble" => %w[ensemble stacking]
  }.freeze

  MIN_FAILURES_PER_GROUP = 5
  MIN_NON_RIDGE_EXPERIMENTS = 3
  META_LEARNER_RELATIVE_THRESHOLD = 0.03

  def self.call(competition, logger: Rails.logger)
    new(competition, logger: logger).call
  end

  def initialize(competition, logger: Rails.logger)
    @competition = competition
    @logger = logger
  end

  def call
    summary = CompetitionSummary.new(@competition)
    stagnant = summary.no_improvement_for

    return unless stagnant >= 5 && (stagnant % 5).zero?

    runs = summary.plateau_runs
    return if runs.empty?

    grouped = group_by_model_type(runs)
    directions = []

    grouped.each do |group_name, experiments|
      next if experiments.size < MIN_FAILURES_PER_GROUP

      analysis = analyze_group(group_name, experiments)
      directions << analysis if analysis
    end

    meta_lesson = detect_meta_learner_failure
    directions << meta_lesson if meta_lesson

    @competition.update!(failed_directions: directions) if directions.any?
  rescue StandardError => e
    @logger.error("[AnalyzePlateau] Failed: #{e.message}")
    @logger.error(e.backtrace.first(5).join("\n"))
  end

  private

  def detect_meta_learner_failure
    stacking_exps = @competition.experiments
      .where(status: "completed")
      .to_a
      .select { |e| e.config&.dig("model") == "stacking" && e.results&.dig("cv_score").is_a?(Numeric) }

    return nil if stacking_exps.size < MIN_NON_RIDGE_EXPERIMENTS + 1

    higher = @competition.higher_is_better

    # Group by meta-learner type
    by_meta = stacking_exps.group_by { |e| e.config.dig("meta_model", "model") || "unknown" }
    return nil if by_meta.size < 2

    # Find the best-performing meta-learner type (by best CV among its experiments)
    best_type, best_exps = by_meta.max_by do |_, exps|
      scores = exps.map { |e| e.results["cv_score"] }
      higher ? scores.max : -scores.min
    end

    best_cv = if higher
      best_exps.map { |e| e.results["cv_score"] }.max
    else
      best_exps.map { |e| e.results["cv_score"] }.min
    end

    # Check all other types combined
    other_exps = stacking_exps.reject { |e| (e.config.dig("meta_model", "model") || "unknown") == best_type }
    return nil if other_exps.size < MIN_NON_RIDGE_EXPERIMENTS

    other_cvs = other_exps.map { |e| e.results["cv_score"] }
    avg_other = other_cvs.sum / other_cvs.size.to_f

    gap = if higher
      best_cv - avg_other
    else
      avg_other - best_cv
    end

    return nil unless best_cv != 0 && gap / best_cv.abs > META_LEARNER_RELATIVE_THRESHOLD

    types_tried = other_exps.map { |e| e.config.dig("meta_model", "model") }.compact.tally
    types_str = types_tried.map { |t, c| "#{t} (#{c})" }.join(", ")
    cv_range = other_cvs.minmax.map { |v| v.round(5) }
    base_count = stacking_exps.first.config.fetch("base_models", []).size

    "**Meta-learner type changes (#{types_str}):** Non-#{best_type} meta-learners averaged CV " \
      "#{avg_other.round(5)} vs best #{best_type}-meta CV #{best_cv.round(5)} across " \
      "#{other_exps.size} experiments (CV range: #{cv_range.join('–')}) — consistently worse. " \
      "The #{best_type} meta-learner is load-bearing; the meta-problem has only #{base_count} features " \
      "(one per base model), which is too small for complex learners to fit without overfitting."
  rescue StandardError => e
    @logger.warn("[AnalyzePlateau] Meta-learner detection failed: #{e.message}")
    nil
  end

  def group_by_model_type(experiments)
    groups = Hash.new { |h, k| h[k] = [] }

    experiments.each do |exp|
      model = exp.config&.dig("model") || "unknown"
      group = MODEL_GROUPS.find { |_, models| models.include?(model) }&.first || "Other"
      groups[group] << exp
    end

    groups
  end

  def analyze_group(group_name, experiments)
    context = experiments.map { |exp|
      cv = exp.results&.dig("cv_score")&.round(5) || "N/A"
      "- CV: #{cv} | Reasoning: #{exp.reasoning&.truncate(200) || 'none'} | Summary: #{exp.summary || 'none'}"
    }.join("\n")

    prompt = <<~PROMPT
      You are a Senior ML Engineer. Review these #{experiments.size} failed #{group_name} experiments that did not improve the best CV score.

      #{context}

      Group them by their core strategy (e.g., "All SVM attempts", "Aggressive Log Transforms") and summarize why they failed in one clear, technical bullet point per group. Do not use experiment IDs. Return only the bullet points, no preamble.
    PROMPT

    raw, status = Open3.capture2(
      "claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6", "--max-turns", "1",
      stdin_data: prompt
    )

    unless status.success?
      @logger.warn("[AnalyzePlateau] LLM call failed for group '#{group_name}': exit #{status.exitstatus}")
      return nil
    end

    "**#{group_name}:**\n#{raw.strip}"
  rescue StandardError => e
    @logger.warn("[AnalyzePlateau] Error analyzing group '#{group_name}': #{e.message}")
    nil
  end
end
