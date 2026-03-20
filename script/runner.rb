require_relative '../config/environment'

competition = KaggleCompetition.find_by(name: 'Predict Customer Churn')

# atomically claim one pending experiment
experiment = competition.experiments
  .where(status: 'pending')
  .order(created_at: :asc)
  .find_one_and_update({ '$set' => { status: 'running' } })

if experiment.nil?
  puts "No pending experiments for #{competition.name}"
  exit
end

config = experiment.config
puts "Running config: #{config.to_json}"

begin
  # validate config limits before training
  validation = JSON.parse(`python3 solvers/solve.py validate '#{config.to_json}'`)
  unless validation['valid']
    experiment.update!(status: 'invalid', results: { errors: validation['errors'] })
    puts "Invalid config: #{validation['errors'].join(', ')}"
    exit
  end

  # run solver
  result = JSON.parse(`python3 solvers/solve.py train '#{config.to_json}'`)

  # update experiment
  experiment.update!(
    results: result,
    status: 'completed'
  )

  puts "Results: #{result.to_json}"
rescue => e
  experiment.update!(status: 'failed', results: { error: e.message })
  raise
end
