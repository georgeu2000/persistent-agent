require_relative '../config/environment'
require_relative '../lib/format_model'
require 'open3'

slug = ARGV[0] || abort("Usage: ruby script/proposer.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")
puts "Using slug: #{competition.slug}"

# get previous results for this competition
history = competition.experiments.order(created_at: :desc).limit(5).to_a

# fetch fresh kaggle data
PYTHON = File.expand_path('../venv/bin/python3', __dir__)

# fetch feature space from competition plugin
feature_space_json, fs_status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'feature_space', slug)
feature_space = begin
  JSON.pretty_generate(JSON.parse(feature_space_json.strip)) if fs_status.success?
rescue JSON::ParserError
  "{}"
end || "{}"

# parse metric direction from competition plugin
meta_json, meta_status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'competition_meta', slug)
meta = if meta_status.success?
  JSON.parse(meta_json.strip) rescue { 'higher_is_better' => true }
else
  { 'higher_is_better' => true }
end
metric_direction = meta['higher_is_better'] ? 'higher is better' : 'lower is better'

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

# our best score (prefer LB score, fall back to CV)
completed = competition.experiments.where(status: 'completed').to_a
higher = meta_status.success? && meta['higher_is_better']
lb_scores = completed.filter_map(&:kaggle_public_score)
cv_scores = completed.filter_map { |e| e.results&.dig('cv_score') }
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

# build prompt
history_text = history.map { |e|
  "config: #{e.config.to_json}, results: #{e.results&.to_json}, reasoning: #{e.reasoning}"
}.join("\n")

prompt_template = File.read(File.expand_path('../../prompts/proposer_prompt.txt', __FILE__))
prompt = prompt_template
  .gsub('{{history}}', history_text.empty? ? "None yet" : history_text)
  .gsub('{{competition_name}}', competition.name)
  .gsub('{{metric}}', competition.metric)
  .gsub('{{metric_direction}}', metric_direction)
  .gsub('{{top_lb_score}}', top_lb_score)
  .gsub('{{our_best_score}}', our_best_score)
  .gsub('{{leaderboard}}', leaderboard)
  .gsub('{{submissions}}', submissions)
  .gsub('{{submitted}}', submitted_text)
  .gsub('{{feature_space}}', feature_space)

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
json_str = raw[raw.index('{')..raw.rindex('}')]
parsed = JSON.parse(json_str)
reasoning = parsed.delete('reasoning')
config = parsed
puts "Proposed #{format_model(config)}"

# save to mongo
competition.experiments.create!(
  config: config,
  reasoning: reasoning,
  status: 'pending'
)
