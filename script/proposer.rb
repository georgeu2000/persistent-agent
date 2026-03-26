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

# our best score (prefer LB score, fall back to CV)
completed = competition.experiments.where(status: 'completed').to_a
lb_scores = completed.filter_map(&:kaggle_public_score)
cv_scores = completed.select { |e| valid_cv_score?(e) }.map { |e| e.results['cv_score'] }
our_best_score = if lb_scores.any?
  best = higher ? lb_scores.max : lb_scores.min
  "#{best.round(5)} (LB)"
elsif cv_scores.any?
  best = higher ? cv_scores.max : cv_scores.min
  "#{best.round(5)} (CV)"
else
  'no completed experiments'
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

# build history summary (compact one-liners for all completed experiments)
history_summary = if all_experiments.any?
  all_experiments.each_with_index.map { |e, i|
    cv = e.results&.dig('cv_score')&.round(5)
    lb = e.kaggle_public_score&.round(5)
    score_str = [ cv ? "CV=#{cv}" : nil, lb ? "LB=#{lb}" : nil ].compact.join(', ')
    score_str = "n/a" if score_str.empty?
    summary_str = e.summary || e.config&.dig('model') || 'unknown'
    "##{i + 1} (#{e.id}) | #{score_str} | #{summary_str} | #{e.reasoning&.truncate(100)}"
  }.join("\n")
else
  "None yet"
end

# find the best experiment (prefer LB score when available, fall back to CV)
lb_experiments = all_experiments.select { |e| s = e.kaggle_public_score; s.is_a?(Numeric) && s.finite? }
cv_experiments = all_experiments.select { |e| valid_cv_score?(e) }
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

experiment_count = all_experiments.size.to_s
best_config_text = if best_experiment
  JSON.pretty_generate(best_experiment.config)
else
  "None yet"
end

# build prompt
prompt_template = File.read(File.expand_path('../../prompts/proposer_prompt.txt', __FILE__))
prompt = prompt_template
  .gsub('{{history_summary}}', history_summary)
  .gsub('{{best_score}}', best_score)
  .gsub('{{best_config}}', best_config_text)
  .gsub('{{experiment_count}}', experiment_count)
  .gsub('{{competition_name}}', competition.name)
  .gsub('{{metric}}', competition.metric)
  .gsub('{{metric_direction}}', metric_direction)
  .gsub('{{top_lb_score}}', top_lb_score)
  .gsub('{{our_best_score}}', our_best_score)
  .gsub('{{leaderboard}}', leaderboard)
  .gsub('{{submissions}}', submissions)
  .gsub('{{submitted}}', submitted_text)
  .gsub('{{feature_space}}', feature_space)
  .gsub('{{stuck_warning}}', stuck_warning)
  .gsub('{{experiments_without_improvement}}', experiments_without_improvement.to_s)

leftover = prompt.scan(/\{\{[a-z_]+\}\}/).uniq
abort("Unresolved placeholders in prompt: #{leftover.join(', ')}") if leftover.any?

# call anthropic
puts "--- PROMPT ---"
puts prompt
puts "--- END PROMPT ---"
anthropic = Anthropic::Client.new(api_key: ENV['ANTHROPIC_REAPER_AI_API_KEY'])
response = anthropic.messages.create(
  model: 'claude-opus-4-6',
  max_tokens: 4096,
  messages: [ { role: 'user', content: prompt } ]
)

raw = response.content.first.text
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
