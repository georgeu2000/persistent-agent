require "csv"

module KaggleScores
  # Parse kaggle submissions CSV and return the public score for the given experiment ID.
  # Returns the score as a Float, or nil if not found/not complete.
  def self.parse_score(csv_output, experiment_id)
    rows = CSV.parse(csv_output, headers: true)
    rows.each do |row|
      next unless row["description"]&.include?(experiment_id.to_s)
      next unless row["status"] == "SubmissionStatus.COMPLETE"
      score = row["publicScore"]&.strip
      return Float(score) rescue nil if score && !score.empty?
    end
    nil
  end
end
