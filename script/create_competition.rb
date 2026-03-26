#!/usr/bin/env ruby
# Usage: rails runner script/create_competition.rb <kaggle-slug> <metric> <higher|lower>
#
# Examples:
#   rails runner script/create_competition.rb titanic accuracy higher
#   rails runner script/create_competition.rb predict-customer-churn roc_auc higher
#   rails runner script/create_competition.rb house-prices-advanced-regression-techniques rmse lower

slug = ARGV[0]
metric = ARGV[1]
direction = ARGV[2]

if slug.nil? || metric.nil? || direction.nil?
  puts "Usage: rails runner script/create_competition.rb <kaggle-slug> <metric> <higher|lower>"
  puts ""
  puts "Examples:"
  puts "  rails runner script/create_competition.rb titanic accuracy higher"
  puts "  rails runner script/create_competition.rb predict-customer-churn roc_auc higher"
  puts "  rails runner script/create_competition.rb house-prices-advanced-regression-techniques rmse lower"
  exit 1
end

unless %w[higher lower].include?(direction)
  abort("Direction must be 'higher' or 'lower', got '#{direction}'")
end

higher_is_better = direction == 'higher'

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

# Verify required files (March Mania and similar competitions use non-standard filenames)
data_files = Dir.glob("#{data_path}/*.csv")
if data_files.empty?
  abort("Error: no CSV files found in #{data_path}. Check the competition slug and data format.")
end

unless File.exist?("#{data_path}/train.csv") || File.exist?("#{data_path}/test.csv")
  puts "Note: train.csv/test.csv not found — this competition may use non-standard data files."
  puts "  Found: #{data_files.map { |f| File.basename(f) }.join(', ')}"
end

# Create or find the competition record
competition = KaggleCompetition.find_or_initialize_by(slug: slug)
competition.name = name
competition.metric = metric
competition.higher_is_better = higher_is_better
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
