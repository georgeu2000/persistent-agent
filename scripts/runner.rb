require_relative '../config/environment'

# find one pending experiment
experiment = Experiment.where(status: 'pending').order(created_at: :asc).first

if experiment.nil?
  puts "No pending experiments"
  exit
end

config = experiment.config
puts "Running config: #{config.to_json}"

# run solver
result = JSON.parse(`python3 solvers/solve.py '#{config.to_json}'`)

# update experiment
experiment.update!(
  results: result,
  status: 'completed'
)

puts "Results: #{result.to_json}"
