require "kaggle_scores"

namespace :kaggle do
  desc "Backfill missing kaggle_public_score for submitted experiments"
  task backfill_scores: :environment do
    kaggle_bin = File.expand_path("../../venv/bin/kaggle", __dir__)

    KaggleCompetition.all.each do |competition|
      missing = competition.experiments.where(:submitted_at.ne => nil, kaggle_public_score: nil)
      next if missing.empty?

      puts "#{competition.slug}: #{missing.count} experiments missing scores"
      output = `#{kaggle_bin} competitions submissions --csv #{competition.slug} 2>&1`

      missing.each do |experiment|
        score = KaggleScores.parse_score(output, experiment.id)
        if score
          experiment.update(kaggle_public_score: score)
          puts "  #{experiment.id}: #{score}"
        else
          puts "  #{experiment.id}: not found"
        end
      end
    end
  end
end
