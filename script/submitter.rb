require_relative '../config/environment'
require_relative '../lib/format_model'
require_relative '../lib/kaggle_scores'
require 'open3'
require 'shellwords'

PYTHON = File.expand_path('../venv/bin/python3', __dir__)

slug = ARGV[0] || abort("Usage: ruby script/submitter.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")

# metric direction from DB (single source of truth)
abort("#{slug}: higher_is_better not set — run rake competitions:create") if competition.higher_is_better.nil?
higher = competition.higher_is_better
puts "Metric: #{competition.metric} (#{higher ? 'higher is better' : 'lower is better'})"

# find the best completed, non-submitted experiment (prefer LB score, fall back to CV)
candidates = competition.experiments
  .where(status: 'completed', submitted_at: nil)
  .to_a

lb_candidates = candidates.select { |e| s = e.kaggle_public_score; s.is_a?(Numeric) && s.finite? }
cv_candidates = candidates.select { |e| s = e.results&.dig('cv_score'); s.is_a?(Numeric) && s.finite? }

best = if lb_candidates.any?
  higher ? lb_candidates.max_by(&:kaggle_public_score) : lb_candidates.min_by(&:kaggle_public_score)
elsif cv_candidates.any?
  higher ? cv_candidates.max_by { |e| e.results['cv_score'] } : cv_candidates.min_by { |e| e.results['cv_score'] }
end

if best.nil?
  puts "No unsubmitted completed experiments for #{competition.name}"
  exit
end

puts "Experiment: #{best.id}"
puts "CV score:   #{best.results&.dig('cv_score')&.round(4) || 'n/a'}"
puts "LB score:   #{best.kaggle_public_score&.round(4) || 'n/a'}"
puts "Model:      #{format_model(best.config)}"

# generate submission CSV
stdout, status = Open3.capture2(PYTHON, '-m', 'solvers.solve', 'submit', competition.slug, best.config.to_json, best.id.to_s)
raise "submit failed with exit code #{status.exitstatus}" unless status.success?
result = JSON.parse(stdout)
submission_file = result['submission_file']
puts "Submission file: #{submission_file}"

# submit to kaggle
cv_score = best.results&.dig('cv_score')
cv_label = cv_score ? "CV #{cv_score.round(6)}" : "no CV"
message = "Experiment #{best.id} - #{cv_label}"
kaggle_bin = 'venv/bin/kaggle'
kaggle_cmd = [ kaggle_bin, 'competitions', 'submit', '-c', competition.slug, '-f', submission_file, '-m', message ]
puts "Submitting: #{kaggle_cmd.shelljoin}"
unless system(*kaggle_cmd)
  abort "Kaggle submission failed (exit code #{$?.exitstatus})"
end

best.update(submitted_at: Time.now)

# poll for leaderboard score
print "\nGetting leaderboard score from Kaggle..."
10.times do
  sleep 15
  output, poll_status = Open3.capture2e(kaggle_bin, 'competitions', 'submissions', '--csv', competition.slug)
  unless poll_status.success?
    print "\n  Warning: kaggle submissions command failed: #{output.lines.first&.strip}"
    next
  end
  score = KaggleScores.parse_score(output, best.id)
  if score
    best.update(kaggle_public_score: score)
    puts "\nLeaderboard score: #{score}"
    exit
  end
  print "."
end
abort "\nERROR: Could not get leaderboard score after 10 attempts."
