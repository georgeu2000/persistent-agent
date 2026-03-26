COMPETITIONS = [
  { slug: "house-prices-advanced-regression-techniques", name: "House Prices", metric: "rmse", higher_is_better: false },
  { slug: "march-machine-learning-mania-2026", name: "March Machine Learning Mania 2026", metric: "brier_score", higher_is_better: false },
  { slug: "playground-series-s6e3", name: "Predict Customer Churn", metric: "roc_auc", higher_is_better: true }
].freeze

namespace :competitions do
  desc "Create all competitions and download their data"
  task create: :environment do
    COMPETITIONS.each do |comp|
      slug = comp[:slug]
      metric = comp[:metric]
      name = comp[:name] || slug.tr("-", " ").gsub(/\b\w/, &:upcase)
      data_path = "data/#{slug}"

      KaggleCompetition.find_or_initialize_by(slug: slug).update!(
        name: name, metric: metric, higher_is_better: comp[:higher_is_better]
      )

      if File.exist?("#{data_path}/train.csv") && File.exist?("#{data_path}/test.csv")
        puts "#{slug}: already downloaded, skipping"
        next
      end

      FileUtils.mkdir_p(data_path)
      puts "#{slug}: downloading..."
      kaggle_bin = File.expand_path("../../venv/bin/kaggle", __dir__)
      system("#{kaggle_bin} competitions download -c #{slug} -p #{data_path}") || abort("Failed to download #{slug}")

      Dir.glob("#{data_path}/*.zip").each do |zip|
        system("unzip -o #{zip} -d #{data_path}")
        File.delete(zip)
      end

      abort("#{slug}: train.csv not found") unless File.exist?("#{data_path}/train.csv")
      abort("#{slug}: test.csv not found") unless File.exist?("#{data_path}/test.csv")
      puts "#{slug}: ready"
    end
  end

  desc "List all competitions"
  task list: :environment do
    KaggleCompetition.all.order_by(created_at: :desc).each do |c|
      status = File.exist?("#{c.data_path}/train.csv") ? "ready" : "missing data"
      puts "  #{c.slug}  metric=#{c.metric}  [#{status}]"
    end
  end
end
