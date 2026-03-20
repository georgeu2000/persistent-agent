require 'spec_helper'
require 'kaggle_scores'

RSpec.describe KaggleScores do
  let(:csv_output) { <<~CSV }
    fileName,date,description,status,publicScore,privateScore
    submission_69bdab7c5b95b6464b483a4b.csv,2026-03-20 22:16:34.787000,Experiment 69bdab7c5b95b6464b483a4b - CV 0.916813,SubmissionStatus.COMPLETE,0.91449,
    submission_69bda86749debb8a86b95c8e.csv,2026-03-20 20:28:37.073000,Experiment 69bda86749debb8a86b95c8e - CV 0.916698,SubmissionStatus.COMPLETE,0.91428,
    submission_69bd9c7b0f77fd27156969fa.csv,2026-03-20 19:17:50.803000,Experiment 69bd9c7b0f77fd27156969fa - CV 0.916034,SubmissionStatus.COMPLETE,0.91341,
    submission_69bc6c1251e8f4240249d006.csv,2026-03-20 14:18:21.263000,Experiment 69bc6c1251e8f4240249d006 - CV 0.915866,SubmissionStatus.COMPLETE,0.91344,
    submission_69bc6c1251e8f4240249d006.csv,2026-03-19 22:11:43.460000,Experiment 69bc6c1251e8f4240249d006 - CV 0.915866,SubmissionStatus.COMPLETE,0.91344,
  CSV

  describe '.parse_score' do
    it 'returns the public score for a matching experiment' do
      score = described_class.parse_score(csv_output, '69bdab7c5b95b6464b483a4b')
      expect(score).to eq(0.91449)
    end

    it 'returns the first match when an experiment has duplicate submissions' do
      score = described_class.parse_score(csv_output, '69bc6c1251e8f4240249d006')
      expect(score).to eq(0.91344)
    end

    it 'returns nil when experiment ID is not found' do
      score = described_class.parse_score(csv_output, 'nonexistent_id')
      expect(score).to be_nil
    end

    it 'returns nil for empty CSV output' do
      score = described_class.parse_score('', '69bdab7c5b95b6464b483a4b')
      expect(score).to be_nil
    end

    it 'returns nil when status is not COMPLETE' do
      pending_csv = <<~CSV
        fileName,date,description,status,publicScore,privateScore
        sub.csv,2026-03-20 22:16:34.787000,Experiment abc123 - CV 0.9,SubmissionStatus.PENDING,,
      CSV
      score = described_class.parse_score(pending_csv, 'abc123')
      expect(score).to be_nil
    end

    it 'returns nil when publicScore is blank' do
      blank_score_csv = <<~CSV
        fileName,date,description,status,publicScore,privateScore
        sub.csv,2026-03-20 22:16:34.787000,Experiment abc123 - CV 0.9,SubmissionStatus.COMPLETE,,
      CSV
      score = described_class.parse_score(blank_score_csv, 'abc123')
      expect(score).to be_nil
    end
  end
end
