require 'rails_helper'
require 'rake'

RSpec.describe 'kaggle:backfill_scores' do
  before(:all) do
    Rails.application.load_tasks
  end

  let(:competition) { KaggleCompetition.create!(name: 'Test', slug: 'test-comp', metric: 'roc_auc', higher_is_better: true) }

  let(:csv_output) { <<~CSV }
    fileName,date,description,status,publicScore,privateScore
    sub1.csv,2026-03-20 22:16:34.787000,Experiment #{submitted_no_score.id} - CV 0.916813,SubmissionStatus.COMPLETE,0.91449,
    sub2.csv,2026-03-20 20:28:37.073000,Experiment #{submitted_with_score.id} - CV 0.916698,SubmissionStatus.COMPLETE,0.91428,
  CSV

  let!(:submitted_no_score) do
    competition.experiments.create!(
      config: { 'model' => 'xgboost' },
      status: 'completed',
      submitted_at: Time.now,
      kaggle_public_score: nil
    )
  end

  let!(:submitted_with_score) do
    competition.experiments.create!(
      config: { 'model' => 'lightgbm' },
      status: 'completed',
      submitted_at: Time.now,
      kaggle_public_score: 0.91428
    )
  end

  let!(:not_submitted) do
    competition.experiments.create!(
      config: { 'model' => 'catboost' },
      status: 'completed',
      submitted_at: nil,
      kaggle_public_score: nil
    )
  end

  before do
    allow_any_instance_of(Kernel).to receive(:`).and_call_original
    allow_any_instance_of(Kernel).to receive(:`).with(
      a_string_matching(/competitions submissions --csv #{competition.slug}/)
    ).and_return(csv_output)
  end

  it 'backfills kaggle_public_score for submitted experiments missing scores' do
    expect { Rake::Task['kaggle:backfill_scores'].invoke }.to output(/#{submitted_no_score.id}: 0.91449/).to_stdout

    submitted_no_score.reload
    expect(submitted_no_score.kaggle_public_score).to eq(0.91449)
  end

  it 'does not change experiments that already have scores' do
    Rake::Task['kaggle:backfill_scores'].reenable
    expect { Rake::Task['kaggle:backfill_scores'].invoke }.not_to output(/#{submitted_with_score.id}/).to_stdout

    submitted_with_score.reload
    expect(submitted_with_score.kaggle_public_score).to eq(0.91428)
  end

  it 'does not touch unsubmitted experiments' do
    Rake::Task['kaggle:backfill_scores'].reenable
    Rake::Task['kaggle:backfill_scores'].invoke

    not_submitted.reload
    expect(not_submitted.kaggle_public_score).to be_nil
  end
end
