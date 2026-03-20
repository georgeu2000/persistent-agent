require_relative '../config/environment'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)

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

if config['model'] == 'ensemble'
  models_summary = config['models'].each_with_index.map { |m, i|
    weight = config['weights']&.at(i)
    weight_str = weight ? " (weight: #{weight})" : ""
    "  #{i + 1}. #{m['model']}#{weight_str}"
  }.join("\n")
  puts "Running ensemble (#{config['n_folds']}-fold):\n#{models_summary}"
else
  puts "Running #{config['model']} (#{config['n_folds']}-fold)"
end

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
