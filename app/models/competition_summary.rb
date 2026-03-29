class CompetitionSummary
  attr_reader :competition

  def initialize(competition)
    @competition = competition
  end

  def experiments_count
    completed_experiments.size
  end

  def best_cv
    best_cv_experiment&.results&.dig("cv_score")
  end

  def best_cv_experiment
    @best_cv_experiment ||= best_by(:cv)
  end

  def best_cv_number
    return nil unless best_cv_experiment
    experiment_number(best_cv_experiment)
  end

  def best_lb
    best_lb_experiment&.kaggle_public_score
  end

  def best_lb_experiment
    @best_lb_experiment ||= best_by(:lb)
  end

  def best_lb_number
    return nil unless best_lb_experiment
    experiment_number(best_lb_experiment)
  end

  def cv_lb_gap
    return nil unless best_cv && best_lb
    (best_cv - best_lb).abs
  end

  def no_improvement_for
    completed = completed_experiments
    return 0 if completed.empty?

    completed.size - 1 - last_improvement_index
  end

  def top_by_cv(n)
    scored = completed_experiments.select { |e| valid_cv_score?(e) }

    sorted = if higher_is_better?
      scored.sort_by { |e| -e.results["cv_score"] }
    else
      scored.sort_by { |e| e.results["cv_score"] }
    end

    sorted.first(n).map do |exp|
      {
        number: experiment_number(exp),
        cv: exp.results["cv_score"],
        lb: exp.kaggle_public_score,
        summary: exp.summary
      }
    end
  end

  def top_by_lb(n)
    scored = completed_experiments.select { |e| valid_lb_score?(e) }

    sorted = if higher_is_better?
      scored.sort_by { |e| -e.kaggle_public_score }
    else
      scored.sort_by(&:kaggle_public_score)
    end

    sorted.first(n).map do |exp|
      {
        number: experiment_number(exp),
        cv: exp.results&.dig("cv_score"),
        lb: exp.kaggle_public_score,
        summary: exp.summary
      }
    end
  end

  def best_experiment_with_score
    if best_lb_experiment
      [ best_lb_experiment, "#{best_lb.round(5)} (LB)" ]
    elsif best_cv_experiment
      [ best_cv_experiment, "#{best_cv.round(5)} (CV)" ]
    else
      [ nil, "n/a" ]
    end
  end

  def plateau_runs(limit = 20)
    idx = last_improvement_index
    completed = completed_experiments
    return [] if completed.empty?

    completed[(idx + 1)..].to_a.last(limit)
  end

  def blocker
    last_exp = all_experiments.last
    return nil unless last_exp
    return nil unless last_exp.status == "completed"

    last_cv = last_exp.results&.dig("cv_score")
    return nil unless last_cv && best_cv

    if higher_is_better?
      last_cv < best_cv * 0.95 ? last_exp.summary : nil
    else
      last_cv > best_cv * 1.05 ? last_exp.summary : nil
    end
  end

  def as_json(*)
    {
      competition_name: competition.name,
      metric: competition.metric,
      higher_is_better: competition.higher_is_better,
      experiments_count: experiments_count,
      best_cv: best_cv,
      best_cv_number: best_cv_number,
      best_lb: best_lb,
      best_lb_number: best_lb_number,
      cv_lb_gap: cv_lb_gap,
      no_improvement_for: no_improvement_for,
      top_by_cv: top_by_cv(5),
      blocker: blocker
    }
  end

  private

  def higher_is_better?
    competition.higher_is_better
  end

  def valid_cv_score?(exp)
    score = exp.results&.dig("cv_score")
    score.is_a?(Numeric) && score.finite?
  end

  def valid_lb_score?(exp)
    score = exp.kaggle_public_score
    score.is_a?(Numeric) && score.finite?
  end

  def last_improvement_index
    @last_improvement_index ||= compute_last_improvement_index
  end

  def compute_last_improvement_index
    completed = completed_experiments
    return 0 if completed.empty?

    best_cv_seen = nil
    best_lb_seen = nil
    idx = 0

    completed.each_with_index do |exp, i|
      cv = exp.results&.dig("cv_score")
      lb = exp.kaggle_public_score

      improved = false

      if cv.is_a?(Numeric) && cv.finite?
        if best_cv_seen.nil? || score_better?(cv, best_cv_seen)
          best_cv_seen = cv
          improved = true
        end
      end

      if lb.is_a?(Numeric) && lb.finite?
        if best_lb_seen.nil? || score_better?(lb, best_lb_seen)
          best_lb_seen = lb
          improved = true
        end
      end

      idx = i if improved
    end

    idx
  end

  def score_better?(score, reference)
    if higher_is_better?
      score > reference
    else
      score < reference
    end
  end

  def all_experiments
    @all_experiments ||= competition.experiments.order(created_at: :asc).to_a
  end

  def completed_experiments
    @completed_experiments ||= all_experiments.select { |e| e.status == "completed" }
  end

  def experiment_number(exp)
    all_experiments.index(exp)&.then { |i| i + 1 }
  end

  def best_by(field)
    candidates = case field
    when :cv
      completed_experiments.select { |e| valid_cv_score?(e) }
    when :lb
      completed_experiments.select { |e| valid_lb_score?(e) }
    end

    return nil if candidates.empty?

    if field == :cv
      if higher_is_better?
        candidates.max_by { |e| e.results["cv_score"] }
      else
        candidates.min_by { |e| e.results["cv_score"] }
      end
    else
      if higher_is_better?
        candidates.max_by(&:kaggle_public_score)
      else
        candidates.min_by(&:kaggle_public_score)
      end
    end
  end
end
