require_relative '../config/environment'
require_relative '../lib/format_model'
require_relative '../lib/kaggle_scores'
require 'open3'
require 'shellwords'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)
KAGGLE_BIN = File.expand_path('../venv/bin/kaggle', __dir__)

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

  # submit to Kaggle if requested by the proposer
  if experiment.submit_requested
    puts "Submitting to Kaggle (proposer requested)..."

    # generate submission CSV
    sub_stdout, sub_status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'submit', slug, config.to_json, experiment.id.to_s)
    raise "submit generation failed with exit code #{sub_status.exitstatus}" unless sub_status.success?
    submission_file = JSON.parse(sub_stdout)['submission_file']

    # upload to Kaggle
    cv_score = result['cv_score']
    cv_label = cv_score ? "CV #{cv_score.round(6)}" : "no CV"
    message = "Experiment #{experiment.id} - #{cv_label}"
    unless system(KAGGLE_BIN, 'competitions', 'submit', '-c', slug, '-f', submission_file, '-m', message)
      puts "Warning: Kaggle submission upload failed"
    else
      experiment.update!(submitted_at: Time.now)
      puts "Submitted. Polling for LB score..."

      10.times do
        sleep 15
        output, poll_status = Open3.capture2e(KAGGLE_BIN, 'competitions', 'submissions', '--csv', slug)
        unless poll_status.success?
          print "."
          next
        end
        score = KaggleScores.parse_score(output, experiment.id)
        if score
          experiment.update!(kaggle_public_score: score)
          puts "Leaderboard score: #{score}"
          break
        end
        print "."
      end
    end
  end
rescue => e
  experiment.update!(status: 'failed', results: { error: e.message })
  raise
end
