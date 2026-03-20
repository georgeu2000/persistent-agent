source "https://rubygems.org"

gem "rails", "~> 8.1"
gem "propshaft"
gem "puma", ">= 5.0"
gem "importmap-rails"
gem "turbo-rails"
gem "stimulus-rails"

# Use Redis adapter to run Action Cable in production
# gem "redis", ">= 4.0.1"

gem "anthropic"
gem "ruby-openai", "8.3.0"
gem "awesome_print"
gem "mongoid", "~> 9.0"
gem "ostruct"
gem "csv"

# Reduces boot times through caching; required in config/boot.rb
gem "bootsnap", require: false


group :development, :test do
  gem "rspec-rails"
  gem "mongoid-rspec"
  gem "factory_bot_rails"
end

group :development do
  # Audits gems for known security defects (use config/bundler-audit.yml to ignore issues)
  gem "bundler-audit", require: false

  # Static analysis for security vulnerabilities [https://brakemanscanner.org/]
  gem "brakeman", require: false

  # Ruby linter and formatter [https://rubocop.org/]
  gem "rubocop", require: false
  gem "rubocop-rails-omakase", require: false

  # Use console on exceptions pages [https://github.com/rails/web-console]
  gem "web-console"
end
