require 'anthropic'
require 'mongo'
require 'json'

# connect to mongo
client = Mongo::Client.new(['localhost:27017'], database: 'reaper_ai')
experiments = client[:experiments]

# get previous results
history = experiments.find.sort(timestamp: -1).limit(10).to_a

# build prompt
history_text = history.map { |e|
  "config: #{e['config'].to_json}, cv_score: #{e['cv_score']}"
}.join("\n")

prompt_template = File.read(File.expand_path('../../prompts/proposer.txt', __FILE__))
prompt = prompt_template.gsub('{{history}}', history_text.empty? ? "None yet" : history_text)

# call anthropic
anthropic = Anthropic::Client.new(api_key: ENV['ANTHROPIC_REAPER_AI_API_KEY'])
response = anthropic.messages.create(
  model: 'claude-opus-4-6',
  max_tokens: 4096,
  messages: [{ role: 'user', content: prompt }]
)

raw = response.content.first.text
puts raw
json_str = raw[raw.index('{')..raw.rindex('}')]
parsed = JSON.parse(json_str)
reasoning = parsed.delete('reasoning')
puts "Reasoning: #{reasoning}"
config = parsed
puts config.to_json

# save to mongo
experiments.insert_one({
  config: config,
  reasoning: reasoning,
  status: 'pending',
  timestamp: Time.now
})
