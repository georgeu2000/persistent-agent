#!/usr/bin/env ruby
# Usage: rails runner script/create_competition.rb <kaggle-slug> <metric>
#
# Examples:
#   rails runner script/create_competition.rb titanic accuracy
#   rails runner script/create_competition.rb predict-customer-churn roc_auc
#   rails runner script/create_competition.rb house-prices-advanced-regression-techniques rmse

slug = ARGV[0]
metric = ARGV[1]

if slug.nil? || metric.nil?
  puts "Usage: rails runner script/create_competition.rb <kaggle-slug> <metric>"
  puts ""
  puts "Examples:"
  puts "  rails runner script/create_competition.rb titanic accuracy"
  puts "  rails runner script/create_competition.rb predict-customer-churn roc_auc"
  exit 1
end

name = slug.tr("-", " ").gsub(/\b\w/, &:upcase)
data_path = "data/#{slug}"

# Create data directory and download from Kaggle
FileUtils.mkdir_p(data_path)
puts "Downloading competition data to #{data_path}..."
system("kaggle competitions download -c #{slug} -p #{data_path}") || abort("Failed to download data from Kaggle")

# Unzip if needed
zips = Dir.glob("#{data_path}/*.zip")
zips.each do |zip|
  puts "Unzipping #{zip}..."
  system("unzip -o #{zip} -d #{data_path}")
  File.delete(zip)
end

# Verify required files
unless File.exist?("#{data_path}/train.csv")
  abort("Error: train.csv not found in #{data_path}. Check the competition slug and data format.")
end

unless File.exist?("#{data_path}/test.csv")
  abort("Error: test.csv not found in #{data_path}. Check the competition slug and data format.")
end

# Create or find the competition record
competition = KaggleCompetition.find_or_initialize_by(slug: slug)
competition.name = name
competition.metric = metric
competition.save!

puts ""
puts "Competition ready!"
puts "  Name:   #{competition.name}"
puts "  Slug:   #{competition.slug}"
puts "  Metric: #{competition.metric}"
puts "  Data:   #{data_path}/"
puts "  Files:  #{Dir.glob("#{data_path}/*").map { |f| File.basename(f) }.join(", ")}"
puts ""
puts "Next steps:"
puts "  rails runner script/proposer.rb   # propose an experiment"
puts "  rails runner script/runner.rb     # run pending experiments"
