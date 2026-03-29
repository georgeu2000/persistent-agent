class ErrorAnalysis
  WORST_N = 20
  OVERREPRESENTATION_THRESHOLD = 0.3

  def self.call(competition)
    new(competition).call
  end

  def initialize(competition)
    @competition = competition
  end

  def call
    experiment = best_experiment
    return "" unless experiment

    predictions = experiment.results&.dig("oof_predictions")
    actuals = experiment.results&.dig("oof_actuals")
    return "" unless predictions.is_a?(Array) && actuals.is_a?(Array) && predictions.size == actuals.size
    return "" if predictions.size < WORST_N

    error_data = experiment.results&.dig("error_analysis")
    return "" unless error_data.is_a?(Hash) && error_data["worst_rows"].is_a?(Array)

    residuals = compute_residuals(actuals, predictions)
    stats = residual_statistics(residuals, actuals)
    feature_patterns = analyze_feature_patterns(error_data)
    residual_patterns = analyze_residual_patterns(residuals, actuals, predictions)
    suggestions = generate_suggestions(stats, feature_patterns, residual_patterns)

    format_output(experiment, stats, feature_patterns, residual_patterns, suggestions)
  end

  private

  def best_experiment
    summary = CompetitionSummary.new(@competition)
    exp = summary.best_lb_experiment || summary.best_cv_experiment
    return nil unless exp&.status == "completed"

    exp
  end

  def compute_residuals(actuals, predictions)
    actuals.zip(predictions).map { |a, p| a - p }
  end

  def residual_statistics(residuals, actuals)
    abs_residuals = residuals.map(&:abs).sort
    n = abs_residuals.size

    mean_bias = residuals.sum / n.to_f
    mae = abs_residuals.sum / n.to_f
    median_ae = percentile(abs_residuals, 50)
    p90 = percentile(abs_residuals, 90)
    p95 = percentile(abs_residuals, 95)

    worst_indices = worst_predicted_indices(residuals)
    worst_actuals = worst_indices.map { |i| actuals[i] }
    all_median = percentile(actuals.sort, 50)
    worst_median = percentile(worst_actuals.sort, 50)

    target_cluster = if worst_median > all_median * 1.2
      "high"
    elsif worst_median < all_median * 0.8
      "low"
    else
      "mixed"
    end

    {
      mae: mae,
      median_ae: median_ae,
      p90: p90,
      p95: p95,
      mean_bias: mean_bias,
      bias_direction: mean_bias > 0 ? "low" : "high",
      target_cluster: target_cluster
    }
  end

  def worst_predicted_indices(residuals)
    residuals
      .each_with_index
      .sort_by { |r, _| -r.abs }
      .first(WORST_N)
      .map(&:last)
  end

  def analyze_feature_patterns(error_data)
    worst_rows = error_data["worst_rows"]
    pop_stats = error_data["population_stats"]
    top_features = error_data["top_features"]
    return [] unless worst_rows && pop_stats && top_features

    patterns = []

    top_features.each do |feat|
      stat = pop_stats[feat]
      next unless stat

      if stat["type"] == "numeric"
        values = worst_rows.map { |r| r[feat] }.compact.select { |v| v.is_a?(Numeric) }
        next if values.empty?

        worst_mean = values.sum / values.size.to_f
        pop_mean = stat["mean"]
        pop_std = stat["std"]

        next if pop_std.nil? || pop_std.zero?

        diff = worst_mean - pop_mean
        z = diff / pop_std

        if z.abs > 1.0
          direction = z > 0 ? "higher" : "lower"
          patterns << {
            feature: feat,
            type: :numeric_shift,
            message: "#{feat}: worst rows avg #{worst_mean.round(3)} vs population avg #{pop_mean.round(3)} (#{z.abs.round(1)} std #{direction})"
          }
        else
          patterns << { feature: feat, type: :no_pattern, message: "#{feat}: no significant shift" }
        end
      elsif stat["type"] == "categorical"
        values = worst_rows.map { |r| r[feat] }.compact.map(&:to_s)
        next if values.empty?

        mode = values.tally.max_by(&:last)
        mode_val, mode_count = mode
        mode_fraction = mode_count.to_f / values.size

        if mode_fraction >= OVERREPRESENTATION_THRESHOLD && mode_fraction > stat["top_frequency"] * 1.5
          patterns << {
            feature: feat,
            type: :categorical_cluster,
            message: "#{feat}: #{mode_count}/#{values.size} worst rows share category '#{mode_val}' — overrepresented vs population"
          }
        else
          patterns << { feature: feat, type: :no_pattern, message: "#{feat}: no significant category clustering" }
        end
      end
    end

    patterns
  end

  def analyze_residual_patterns(residuals, actuals, predictions)
    patterns = []
    worst_indices = worst_predicted_indices(residuals)
    worst_residuals = worst_indices.map { |i| residuals[i] }
    worst_actuals = worst_indices.map { |i| actuals[i] }

    over_count = worst_residuals.count { |r| r < 0 }
    under_count = worst_residuals.count { |r| r > 0 }

    if over_count > WORST_N * 0.7
      patterns << "#{over_count}/#{WORST_N} worst predictions are OVER-predictions"
    elsif under_count > WORST_N * 0.7
      patterns << "#{under_count}/#{WORST_N} worst predictions are UNDER-predictions"
    end

    all_p25 = percentile(actuals.sort, 25)
    all_p75 = percentile(actuals.sort, 75)
    high_count = worst_actuals.count { |a| a > all_p75 }
    low_count = worst_actuals.count { |a| a < all_p25 }

    if high_count > WORST_N * 0.5
      patterns << "#{high_count}/#{WORST_N} worst errors are on high-value targets (above 75th percentile)"
    elsif low_count > WORST_N * 0.5
      patterns << "#{low_count}/#{WORST_N} worst errors are on low-value targets (below 25th percentile)"
    end

    patterns
  end

  def generate_suggestions(stats, feature_patterns, residual_patterns)
    suggestions = []

    # Feature-driven suggestions
    significant = feature_patterns.select { |p| p[:type] != :no_pattern }
    significant.first(3).each do |p|
      case p[:type]
      when :numeric_shift
        suggestions << "Investigate #{p[:feature]} — worst predictions cluster at unusual values; consider interaction terms or nonlinear transforms"
      when :categorical_cluster
        suggestions << "Investigate #{p[:feature]} — one category dominates worst predictions; consider target encoding or category-specific features"
      end
    end

    # Residual-driven suggestions
    if stats[:target_cluster] == "high"
      suggestions << "Large errors concentrate on high-value targets — consider log-transforming the target or adding interactions for high-value indicators"
    elsif stats[:target_cluster] == "low"
      suggestions << "Large errors concentrate on low-value targets — consider outlier filtering or separate handling of low-value segments"
    end

    if stats[:p95] > stats[:mae] * 3
      suggestions << "95th percentile error is #{(stats[:p95] / stats[:mae]).round(1)}x the MAE — a few extreme outliers dominate the loss"
    end

    suggestions
  end

  def format_output(experiment, stats, feature_patterns, residual_patterns, suggestions)
    summary = CompetitionSummary.new(@competition)
    exp_num = summary.send(:experiment_number, experiment)
    lb = experiment.kaggle_public_score
    score_str = lb ? "LB #{lb.round(5)}" : "CV #{experiment.results['cv_score'].round(5)}"

    lines = []
    lines << "## ERROR ANALYSIS (from best experiment ##{exp_num}, #{score_str})"
    lines << ""
    lines << "Residual summary:"
    lines << "- MAE: #{stats[:mae].round(4)}, Median AE: #{stats[:median_ae].round(4)}, 90th pctl: #{stats[:p90].round(4)}, 95th pctl: #{stats[:p95].round(4)}"
    lines << "- Bias: predictions skew #{stats[:mean_bias].abs.round(4)} too #{stats[:bias_direction]} on average"
    lines << "- Large errors concentrate on #{stats[:target_cluster]}-value targets"

    significant_features = feature_patterns.reject { |p| p[:type] == :no_pattern }
    if significant_features.any?
      lines << ""
      lines << "Worst #{WORST_N} predictions — feature patterns (by importance rank):"
      feature_patterns.first(7).each { |p| lines << "- #{p[:message]}" }
    end

    if residual_patterns.any?
      lines << ""
      lines << "Residual patterns:"
      residual_patterns.each { |p| lines << "- #{p}" }
    end

    if suggestions.any?
      lines << ""
      lines << "Suggested directions:"
      suggestions.each { |s| lines << "- #{s}" }
    end

    lines.join("\n")
  end

  def percentile(sorted_array, pct)
    return 0.0 if sorted_array.empty?

    k = (pct / 100.0 * (sorted_array.size - 1))
    f = k.floor
    c = k.ceil
    if f == c
      sorted_array[f].to_f
    else
      sorted_array[f] * (c - k) + sorted_array[c] * (k - f)
    end
  end
end
