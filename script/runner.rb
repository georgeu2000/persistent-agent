require_relative '../config/environment'
require_relative '../lib/format_model'
require 'open3'
require 'shellwords'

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
  slug = experiment.kaggle_competition.slug

  # validate config limits before training
  stdout, status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'validate', config.to_json)
  raise "validate failed with exit code #{status.exitstatus}" unless status.success?
  validation = JSON.parse(stdout)
  unless validation['valid']
    experiment.update!(status: 'invalid', results: { errors: validation['errors'] })
    puts "Invalid config: #{validation['errors'].join(', ')}"
    exit
  end

  # run solver
  start_time = Time.now
  stdout, status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'train', slug, config.to_json)
  raise "train failed with exit code #{status.exitstatus}" unless status.success?
  result = JSON.parse(stdout)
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
