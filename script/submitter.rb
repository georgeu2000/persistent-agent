require_relative '../config/environment'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)

slug = ARGV[0] || abort("Usage: ruby script/submitter.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")

# find the best completed experiment by cv_score
best = competition.experiments
  .where(status: 'completed')
  .to_a
  .max_by { |e| e.results&.dig('cv_score') || 0 }

if best.nil?
  puts "No completed experiments for #{competition.name}"
  exit
end

puts "Best experiment: #{best.id}"
puts "CV score: #{best.results['cv_score']}"
puts "Config: #{best.config.to_json}"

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
