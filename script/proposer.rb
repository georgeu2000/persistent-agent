require_relative "../config/environment"

slug = ARGV[0] || abort("Usage: ruby script/proposer.rb <competition-slug>")
competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")

puts "Using slug: #{competition.slug}"

begin
  experiment = ProposerService.new(competition).call
  puts "Created experiment: #{experiment.summary}"
rescue ProposerService::Error => e
  abort(e.message)
end
