require_relative '../config/environment'

competition = KaggleCompetition.find_by(name: 'Predict Customer Churn')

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

result = JSON.parse(`python3 solvers/solve.py submit '#{best.config.to_json}' #{best.id}`)
puts "Submission file: #{result['submission_file']}"
