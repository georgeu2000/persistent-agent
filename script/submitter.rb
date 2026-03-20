require_relative '../config/environment'
require_relative '../lib/format_model'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)

slug = ARGV[0] || abort("Usage: ruby script/submitter.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")

# find the best completed, non-submitted experiment by cv_score
best = competition.experiments
  .where(status: 'completed', submitted_at: nil)
  .to_a
  .max_by { |e| e.results&.dig('cv_score') || 0 }

if best.nil?
  puts "No unsubmitted completed experiments for #{competition.name}"
  exit
end

puts "Experiment: #{best.id}"
puts "CV score:   #{best.results['cv_score'].round(4)}"
puts "Model:      #{format_model(best.config)}"

# generate submission CSV
result = JSON.parse(`#{PYTHON} solvers/solve.py submit '#{best.config.to_json}' #{best.id}`)
submission_file = result['submission_file']
puts "Submission file: #{submission_file}"

# submit to kaggle
message = "Experiment #{best.id} - CV #{best.results['cv_score'].round(6)}"
kaggle_bin = 'venv/bin/kaggle'
kaggle_cmd = "#{kaggle_bin} competitions submit -c #{competition.slug} -f #{submission_file} -m '#{message}'"
puts "Submitting: #{kaggle_cmd}"
system(kaggle_cmd)

best.update(submitted_at: Time.now)

# poll for leaderboard score
print "Getting leaderboard score from Kaggle..."
10.times do
  sleep 15
  output = `#{kaggle_bin} competitions submissions #{competition.slug} 2>&1`
  output.each_line do |line|
    next unless line.include?(best.id.to_s)
    next unless line.include?('SubmissionStatus.COMPLETE')
    # publicScore is the second-to-last column
    cols = line.split(/\s{2,}/)
    score = cols[-2]&.strip
    if score&.match?(/^\d+\.\d+$/)
      best.update(leaderboard_score: score.to_f)
      puts "\nLeaderboard score: #{score}"
      exit
    end
  end
  print "."
end
abort "\nERROR: Could not get leaderboard score after 10 attempts."
