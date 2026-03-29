class PromptBuilder
  PROMPT_TEMPLATE_PATH = Rails.root.join("prompts/proposer_prompt.txt").to_s

  def initialize(competition:, limits:, feature_space:, leaderboard:, submissions:)
    @competition = competition
    @limits = limits
    @feature_space = feature_space
    @leaderboard = leaderboard
    @submissions = submissions
    @summary = CompetitionSummary.new(competition)
  end

  def build
    prompt = template
    substitutions.each { |key, value| prompt = prompt.gsub("{{#{key}}}", value.to_s) }

    leftover = prompt.scan(/\{\{[a-z_]+\}\}/).uniq
    raise "Unresolved placeholders in prompt: #{leftover.join(', ')}" if leftover.any?

    prompt
  end

  private

  attr_reader :competition, :limits, :feature_space, :leaderboard, :submissions, :summary

  def template
    File.read(PROMPT_TEMPLATE_PATH)
  end

  def substitutions
    higher = competition.higher_is_better
    metric_direction = higher ? "higher is better" : "lower is better"
    best_exp, best_score = summary.best_experiment_with_score

    {
      "top5_cv" => top5_cv_text,
      "top5_lb" => top5_lb_text,
      "last_experiments" => last_experiments_text,
      "best_score" => best_score,
      "best_config" => best_exp ? JSON.pretty_generate(best_exp.config) : "None yet",
      "experiment_count" => summary.experiments_count.to_s,
      "stagnant_count" => summary.no_improvement_for.to_s,
      "competition_name" => competition.name,
      "metric" => competition.metric,
      "metric_direction" => metric_direction,
      "top_lb_score" => extract_top_lb_score,
      "our_best_score" => best_score,
      "leaderboard" => leaderboard,
      "submissions" => submissions,
      "submitted" => submitted_text,
      "available_columns" => available_columns_text,
      "suggested_transforms" => suggested_transforms_text,
      "stuck_warning" => stuck_warning(best_score),
      "cv_lb_warning" => cv_lb_warning,
      "submissions_remaining" => submissions_remaining.to_s,
      "max_n_folds" => limits.fetch("max_n_folds", 5).to_s,
      "max_iterations" => limits.fetch("max_iterations", 1000).to_s,
      "feature_importance" => feature_importance_text,
      "model_correlation_matrix" => model_correlation_matrix_text,
      "target_description" => target_description_text,
      "feature_dictionary" => feature_dictionary_text,
      "lessons_learned" => lessons_learned_text
    }
  end

  def parsed_feature_space
    @parsed_feature_space ||= JSON.parse(feature_space)
  rescue JSON::ParserError => e
    Rails.logger.warn("[PromptBuilder] Feature space JSON parse error for #{competition.slug}: #{e.message}")
    @feature_space_parse_error = true
    {}
  end

  def feature_space_parse_error?
    parsed_feature_space unless defined?(@feature_space_parse_error)
    @feature_space_parse_error == true
  end

  MAX_DISPLAYED_COLUMNS = 200

  def available_columns_text
    return "(feature_space JSON was invalid — columns unavailable)" if feature_space_parse_error?

    cols = parsed_feature_space["available_columns"]
    return "(not available)" unless cols.is_a?(Array) && cols.any?

    if cols.size > MAX_DISPLAYED_COLUMNS
      cols.first(MAX_DISPLAYED_COLUMNS).join(", ") + " ... (#{cols.size - MAX_DISPLAYED_COLUMNS} more)"
    else
      cols.join(", ")
    end
  end

  def suggested_transforms_text
    return "(feature_space JSON was invalid)" if feature_space_parse_error?

    transforms = parsed_feature_space.except("available_columns")
    transforms.any? ? JSON.pretty_generate(transforms) : "{}"
  end

  def format_top_entry(entry)
    "##{entry[:number]} | CV #{entry[:cv]&.round(5) || '---'} | LB #{entry[:lb]&.round(5) || '---'} | #{entry[:summary] || 'unknown'}"
  end

  def top5_cv_text
    top = summary.top_by_cv(5)
    return "None yet" if top.empty?

    top.map { |e| format_top_entry(e) }.join("\n")
  end

  def top5_lb_text
    top = summary.top_by_lb(5)
    return "None yet" if top.empty?

    top.map { |e| format_top_entry(e) }.join("\n")
  end

  def last_experiments_text
    all = competition.experiments.order(created_at: :asc).to_a
    return "None yet" if all.empty?

    all.last(10).map { |e|
      idx = experiment_index[e.id.to_s]
      cv = e.results&.dig("cv_score")&.round(5)
      lb = e.kaggle_public_score&.round(5)
      summary_str = e.summary || e.config&.dig("model") || "unknown"
      status_tag = e.status == "completed" ? "" : " [#{e.status}]"
      "##{idx} | CV #{cv || '---'} | LB #{lb || '---'} | #{summary_str}#{status_tag}"
    }.join("\n")
  end

  def submitted_text
    submitted = competition.experiments.where(:submitted_at.ne => nil, :kaggle_public_score.ne => nil).to_a
    if submitted.any?
      index = experiment_index
      submitted.map { |e|
        num = index[e.id.to_s]
        "- ##{num} CV #{e.results&.dig('cv_score')&.round(4)} → LB #{e.kaggle_public_score.round(4)}"
      }.join("\n")
    else
      "None yet"
    end
  end

  def extract_top_lb_score
    lines = leaderboard.lines.map(&:strip)
    sep_idx = lines.index { |l| l.start_with?("---") }
    if sep_idx && lines[sep_idx + 1]
      lines[sep_idx + 1].split.last
    else
      Rails.logger.warn("[PromptBuilder] Could not parse top LB score from leaderboard output")
      "unknown (parse failed)"
    end
  rescue StandardError => e
    Rails.logger.warn("[PromptBuilder] Leaderboard parse error: #{e.message}")
    "unknown (parse error)"
  end

  def stuck_warning(best_score)
    stale = summary.no_improvement_for
    if stale >= 10
      "URGENT: PLATEAU DETECTED. You have run #{stale} experiments without a win. You are now in RESET mode. Your primary goal is to simplify the feature set (ablate low-importance features) and increase model diversity (force non-tree models like Ridge/KNN). Do not tweak parameters."
    elsif stale >= 5
      "Note: Recent experiments haven't improved. Consider wider exploration or fundamentally different models."
    else
      "The best experiment so far scored #{best_score}. Build on it \u2014 explore nearby configs, tune hyperparameters, or add feature engineering variations."
    end
  end

  KAGGLE_DAILY_LIMIT = 5

  def submissions_remaining
    today_utc = Time.now.utc.to_date
    submitted_today = competition.experiments.to_a.count do |e|
      e.submitted_at && e.submitted_at.to_time.utc.to_date == today_utc
    end
    KAGGLE_DAILY_LIMIT - submitted_today
  end

  def cv_lb_warning
    best_cv_exp = summary.best_cv_experiment
    best_lb_exp = summary.best_lb_experiment
    return "" unless best_cv_exp && best_lb_exp

    lb_of_best_cv = best_cv_exp.kaggle_public_score
    gap = lb_of_best_cv &&
          best_cv_exp.id != best_lb_exp.id &&
          (lb_of_best_cv - best_lb_exp.kaggle_public_score).abs

    if gap && gap > 0.05 * best_cv_exp.results["cv_score"]
      best_cv_score = best_cv_exp.results["cv_score"].round(5)
      <<~WARNING
        \u26A0\uFE0F CV\u2192LB GAP DETECTED (>5% of CV score):
        - Best CV experiment (##{summary.best_cv_number}, CV #{best_cv_score}) scored #{lb_of_best_cv.round(5)} on LB
        - Best LB experiment (##{summary.best_lb_number}) scored #{best_lb_exp.kaggle_public_score.round(5)} on LB
        - Gap: #{gap.round(5)} (#{(gap / best_cv_score * 100).round(1)}% of CV score)

        The most common cause is feature engineering that leaks or overfits.
        Before changing models, try an experiment that removes recently added
        custom aggregations and interactions, reverting to simpler features.
        Model diversity changes rarely fix a CV\u2192LB gap.

        MANDATORY RULES while gap exists:
        - DO NOT use feature engineering techniques from the best CV experiments that are absent from the best LB experiments
        - EXPLOIT only around the best LB config (shown above as best experiment)
        - DO NOT treat CV improvement as progress \u2014 only LB improvement counts
        - Gap resolves when best CV and best LB experiments are the same or within 2% of each other on LB
      WARNING
    else
      ""
    end
  end

  def latest_completed_experiment
    @latest_completed_experiment ||= competition.experiments.where(status: "completed").order(created_at: :desc).first
  end

  def feature_importance_text
    exp = latest_completed_experiment
    return "(Not available yet)" unless exp
    exp.feature_importance.presence || exp.results&.dig("feature_importance").presence || "(Not available yet)"
  end

  def model_correlation_matrix_text
    exp = latest_completed_experiment
    return "(Not available yet)" unless exp
    exp.model_correlation_matrix.presence || exp.results&.dig("model_correlation_matrix").presence || "(Not available yet)"
  end

  def experiment_index
    @experiment_index ||= competition.experiments.order(created_at: :asc).each_with_index.to_h { |e, i| [ e.id.to_s, i + 1 ] }
  end

  def lessons_learned_text
    directions = competition.failed_directions
    return "" unless directions.is_a?(Array) && directions.any?

    lines = directions.join("\n\n")
    <<~SECTION
      ## Lessons Learned from the Current Plateau

      The following directions have been analyzed and found unproductive. Do NOT repeat these strategies:

      #{lines}
    SECTION
  end

  def target_description_text
    "The _target is the variable to predict."
  end

  def feature_dictionary_text
    exp = latest_completed_experiment
    return "(Not available yet)" unless exp
    exp.feature_dictionary.presence || exp.results&.dig("feature_dictionary").presence || "(Not available yet)"
  end
end
