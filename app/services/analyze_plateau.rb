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

    @competition.update!(failed_directions: directions) if directions.any?
  rescue StandardError => e
    @logger.error("[AnalyzePlateau] Failed: #{e.message}")
    @logger.error(e.backtrace.first(5).join("\n"))
  end

  private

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
