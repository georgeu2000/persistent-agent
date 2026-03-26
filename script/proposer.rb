require_relative '../config/environment'
require_relative '../lib/format_model'
require 'open3'

slug = ARGV[0] || abort("Usage: ruby script/proposer.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")
puts "Using slug: #{competition.slug}"

# get all experiments for this competition (oldest first for chronological history)
all_experiments = competition.experiments.where(status: 'completed').order(created_at: :asc).to_a

# fetch fresh kaggle data
PYTHON = File.expand_path('../venv/bin/python3', __dir__)

# fetch hard limits from solver
limits_json, limits_status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'limits')
limits = limits_status.success? ? JSON.parse(limits_json.strip) : {}
max_n_folds = limits.fetch('max_n_folds', 5).to_s
max_iterations = limits.fetch('max_iterations', 1000).to_s

# fetch feature space from competition plugin
feature_space_json, fs_status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'feature_space', slug)
feature_space = begin
  JSON.pretty_generate(JSON.parse(feature_space_json.strip)) if fs_status.success?
rescue JSON::ParserError
  "{}"
end || "{}"

# metric direction from DB (single source of truth)
abort("#{slug}: higher_is_better not set — run rake competitions:create") if competition.higher_is_better.nil?
higher = competition.higher_is_better
metric_direction = higher ? 'higher is better' : 'lower is better'
puts "Metric: #{competition.metric} (#{metric_direction})"

kaggle_bin = 'venv/bin/kaggle'
leaderboard = `#{kaggle_bin} competitions leaderboard #{competition.slug} --show 2>&1`.strip
submissions = `#{kaggle_bin} competitions submissions #{competition.slug} 2>&1`.strip

# extract top LB score from the first data row (last column value after the --- separator)
top_lb_score = begin
  lines = leaderboard.lines.map(&:strip)
  sep_idx = lines.index { |l| l.start_with?('---') }
  if sep_idx && lines[sep_idx + 1]
    lines[sep_idx + 1].split.last
  else
    'unknown'
  end
rescue StandardError
  'unknown'
end

def valid_cv_score?(experiment)
  score = experiment.results&.dig('cv_score')
  score.is_a?(Numeric) && score.finite?
end

# build submitted experiments text (CV → LB mapping)
submitted = competition.experiments.where(:submitted_at.ne => nil, :kaggle_public_score.ne => nil).to_a
submitted_text = if submitted.any?
  submitted.map { |e|
    "- CV #{e.results&.dig('cv_score')&.round(4)} → LB #{e.kaggle_public_score.round(4)}"
  }.join("\n")
else
  "None yet"
end

# filter experiments with valid scores (needed for top-N and best-experiment logic)
lb_experiments = all_experiments.select { |e| s = e.kaggle_public_score; s.is_a?(Numeric) && s.finite? }
cv_experiments = all_experiments.select { |e| valid_cv_score?(e) }

# helper to format an experiment as a one-liner
experiment_index = all_experiments.each_with_index.to_h { |e, i| [ e.id.to_s, i + 1 ] }
format_exp = ->(e, idx) {
  cv = e.results&.dig('cv_score')&.round(5)
  lb = e.kaggle_public_score&.round(5)
  summary_str = e.summary || e.config&.dig('model') || 'unknown'
  "##{idx} | CV #{cv || '---'} | LB #{lb || '---'} | #{summary_str}"
}

# top 5 by CV score
top5_cv_text = if cv_experiments.any?
  sorted = higher ? cv_experiments.sort_by { |e| -e.results['cv_score'] } : cv_experiments.sort_by { |e| e.results['cv_score'] }
  sorted.first(5).map { |e| format_exp.(e, experiment_index[e.id.to_s]) }.join("\n")
else
  "None yet"
end

# top 5 by LB score
top5_lb_text = if lb_experiments.any?
  sorted = higher ? lb_experiments.sort_by { |e| -e.kaggle_public_score } : lb_experiments.sort_by(&:kaggle_public_score)
  sorted.first(5).map { |e| format_exp.(e, experiment_index[e.id.to_s]) }.join("\n")
else
  "None yet"
end

# last 10 experiments (recent trajectory)
last_experiments_text = if all_experiments.any?
  all_experiments.last(10).map { |e| format_exp.(e, experiment_index[e.id.to_s]) }.join("\n")
else
  "None yet"
end

# find the best experiment (prefer LB score when available, fall back to CV)
best_experiment, best_score = if lb_experiments.any?
  exp = higher ? lb_experiments.max_by(&:kaggle_public_score) : lb_experiments.min_by(&:kaggle_public_score)
  [ exp, "#{exp.kaggle_public_score.round(5)} (LB)" ]
elsif cv_experiments.any?
  exp = higher ? cv_experiments.max_by { |e| e.results['cv_score'] } : cv_experiments.min_by { |e| e.results['cv_score'] }
  [ exp, "#{exp.results['cv_score'].round(5)} (CV)" ]
else
  [ nil, "n/a" ]
end
# compute consecutive experiments without improvement
experiments_without_improvement = 0
if cv_experiments.any?
  best_so_far = nil
  cv_experiments.each do |e|
    score = e.results['cv_score']
    if best_so_far.nil? || (higher ? score > best_so_far : score < best_so_far)
      best_so_far = score
      experiments_without_improvement = 0
    else
      experiments_without_improvement += 1
    end
  end
end

stuck_warning = if experiments_without_improvement >= 5
  "⚠️ You have run #{experiments_without_improvement} experiments without improvement. You MUST try something fundamentally different — stacking, a completely different feature set, or a model type not yet tried."
else
  "The best experiment so far scored #{best_score}. Build on it — explore nearby configs, tune hyperparameters, or add feature engineering variations."
end

cv_lb_warning = begin
  if lb_experiments.any? && cv_experiments.any?
    best_cv_exp = higher ? cv_experiments.max_by { |e| e.results['cv_score'] } : cv_experiments.min_by { |e| e.results['cv_score'] }
    best_lb_exp = higher ? lb_experiments.max_by(&:kaggle_public_score) : lb_experiments.min_by(&:kaggle_public_score)

    lb_of_best_cv = best_cv_exp&.kaggle_public_score
    diverged = lb_of_best_cv &&
               best_cv_exp.id != best_lb_exp.id &&
               (lb_of_best_cv - best_lb_exp.kaggle_public_score).abs > 0.002

    if diverged
      best_cv_score = best_cv_exp.results['cv_score'].round(5)
      <<~WARNING
        ⚠️ CV AND LB ARE DIVERGING:
        - Best CV experiment (##{experiment_index[best_cv_exp.id.to_s]}, CV #{best_cv_score}) scored #{lb_of_best_cv.round(5)} on LB
        - Best LB experiment (##{experiment_index[best_lb_exp.id.to_s]}) scored #{best_lb_exp.kaggle_public_score.round(5)} on LB
        - These are different experiments — CV is NOT a reliable signal right now.

        MANDATORY RULES while divergence exists:
        - DO NOT use feature engineering techniques from the best CV experiments that are absent from the best LB experiments
        - EXPLOIT only around the best LB config (shown above as best experiment)
        - DO NOT treat CV improvement as progress — only LB improvement counts
        - Divergence resolves when best CV experiment and best LB experiment are the same or within 0.001 of each other on LB
      WARNING
    else
      ""
    end
  else
    ""
  end
end

experiment_count = all_experiments.size.to_s
best_config_text = if best_experiment
  JSON.pretty_generate(best_experiment.config)
else
  "None yet"
end

# build prompt
prompt_template = File.read(File.expand_path('../../prompts/proposer_prompt.txt', __FILE__))
prompt = prompt_template
  .gsub('{{top5_cv}}', top5_cv_text)
  .gsub('{{top5_lb}}', top5_lb_text)
  .gsub('{{last_experiments}}', last_experiments_text)
  .gsub('{{best_score}}', best_score)
  .gsub('{{best_config}}', best_config_text)
  .gsub('{{experiment_count}}', experiment_count)
  .gsub('{{competition_name}}', competition.name)
  .gsub('{{metric}}', competition.metric)
  .gsub('{{metric_direction}}', metric_direction)
  .gsub('{{top_lb_score}}', top_lb_score)
  .gsub('{{our_best_score}}', best_score)
  .gsub('{{leaderboard}}', leaderboard)
  .gsub('{{submissions}}', submissions)
  .gsub('{{submitted}}', submitted_text)
  .gsub('{{feature_space}}', feature_space)
  .gsub('{{stuck_warning}}', stuck_warning)
  .gsub('{{cv_lb_warning}}', cv_lb_warning)
  .gsub('{{max_n_folds}}', max_n_folds)
  .gsub('{{max_iterations}}', max_iterations)

leftover = prompt.scan(/\{\{[a-z_]+\}\}/).uniq
abort("Unresolved placeholders in prompt: #{leftover.join(', ')}") if leftover.any?

# call claude cli
puts "--- PROMPT ---"
puts prompt
puts "--- END PROMPT ---"
raw, status = Open3.capture2(
  'claude', '-p', '--output-format', 'text', '--model', 'claude-opus-4-6', '--max-turns', '1',
  stdin_data: prompt
)
abort("Claude CLI failed (exit #{status.exitstatus}):\n#{raw}") unless status.success?
Rails.logger.info("[Proposer] Response:\n#{raw}")
first_brace = raw.index('{')
last_brace = raw.rindex('}')
abort("Proposer response contained no JSON object:\n#{raw}") unless first_brace && last_brace
json_str = raw[first_brace..last_brace]
parsed = JSON.parse(json_str)
reasoning = parsed.delete('reasoning')
summary = parsed.delete('summary')
config = parsed
puts "Proposed #{format_model(config)}"

# save to mongo
competition.experiments.create!(
  config: config,
  reasoning: reasoning,
  summary: summary,
  status: 'pending'
)
