require_relative '../config/environment'

slug = ARGV[0] || abort("Usage: ruby script/proposer.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")
puts "Using slug: #{competition.slug}"

# get previous results for this competition
history = competition.experiments.order(created_at: :desc).limit(5).to_a

# fetch fresh kaggle data
kaggle_bin = 'venv/bin/kaggle'
leaderboard = `#{kaggle_bin} competitions leaderboard #{competition.slug} --show 2>&1`.strip
submissions = `#{kaggle_bin} competitions submissions #{competition.slug} 2>&1`.strip

# build prompt
history_text = history.map { |e|
  "config: #{e.config.to_json}, results: #{e.results&.to_json}, reasoning: #{e.reasoning}"
}.join("\n")

prompt_template = File.read(File.expand_path('../../prompts/proposer_prompt.txt', __FILE__))
prompt = prompt_template
  .gsub('{{history}}', history_text.empty? ? "None yet" : history_text)
  .gsub('{{competition_name}}', competition.name)
  .gsub('{{metric}}', competition.metric)
  .gsub('{{leaderboard}}', leaderboard)
  .gsub('{{submissions}}', submissions)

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
if config['model'] == 'ensemble'
  models_summary = config['models'].each_with_index.map { |m, i|
    weight = config['weights']&.at(i)
    weight_str = weight ? " (weight: #{weight})" : ""
    "  #{i + 1}. #{m['model']}#{weight_str}"
  }.join("\n")
  puts "Proposed ensemble (#{config['n_folds']}-fold):\n#{models_summary}"
else
  puts "Proposed #{config['model']} (#{config['n_folds']}-fold)"
end

# save to mongo
competition.experiments.create!(
  config: config,
  reasoning: reasoning,
  status: 'pending'
)
