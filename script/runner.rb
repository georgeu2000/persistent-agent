require_relative '../config/environment'
require_relative '../lib/format_model'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)

# atomically claim one pending experiment
experiment = Experiment
  .where(status: 'pending')
  .order(created_at: :asc)
  .find_one_and_update({ '$set' => { status: 'running' } })

if experiment.nil?
  puts "No pending experiments"
  exit
end

config = experiment.config

puts "Running #{format_model(config)}"

begin
  # validate config limits before training
  validation = JSON.parse(`#{PYTHON} solvers/solve.py validate '#{config.to_json}'`)
  unless validation['valid']
    experiment.update!(status: 'invalid', results: { errors: validation['errors'] })
    puts "Invalid config: #{validation['errors'].join(', ')}"
    exit
  end

  # run solver
  start_time = Time.now
  result = JSON.parse(`#{PYTHON} solvers/solve.py train '#{config.to_json}'`)
  result['duration_seconds'] = (Time.now - start_time).round

  # update experiment
  experiment.update!(
    results: result,
    status: 'completed'
  )

  puts "CV Score: #{result['cv_score'].round(6)} ± #{result['std'].round(6)} (#{result['duration_seconds']}s)"
rescue => e
  experiment.update!(status: 'failed', results: { error: e.message })
  raise
end
