# Usage: rake "prompt[house-prices-advanced-regression-techniques]"
desc "Print the proposer prompt for a competition"
task :prompt, [ :slug ] => :environment do |_t, args|
  slug = args[:slug]
  unless slug
    last_experiment = Experiment.order(created_at: :desc).first
    abort("No experiments found — pass a slug: rake prompt[<slug>]") unless last_experiment
    slug = last_experiment.kaggle_competition.slug
    puts "[prompt] Defaulting to last experiment's competition: #{slug}"
  end
  competition = KaggleCompetition.find_by(slug: slug) || abort("Competition not found: #{slug}")

  puts ProposerService.new(competition).build_prompt
end
