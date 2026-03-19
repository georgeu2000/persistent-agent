require_relative '../config/environment'

competition = KaggleCompetition.find_by(name: 'Predict Customer Churn')

# find one pending experiment for this competition
experiment = competition.experiments.where(status: 'pending').order(created_at: :asc).first

if experiment.nil?
  puts "No pending experiments for #{competition.name}"
  exit
end

config = experiment.config
puts "Running config: #{config.to_json}"

# run solver
result = JSON.parse(`python3 solvers/solve.py train '#{config.to_json}'`)

# update experiment
experiment.update!(
  results: result,
  status: 'completed'
)

puts "Results: #{result.to_json}"
