class Experiment
  include Mongoid::Document
  include Mongoid::Timestamps

  field :config, type: Hash
  field :reasoning, type: String
  field :summary, type: String
  field :results, type: Hash
  field :status, type: String, default: "pending"
  field :submitted_at, type: Time
  field :kaggle_public_score, type: Float
  field :submit_requested, type: Boolean, default: false

  field :prompt_version, type: Integer

  field :feature_importance, type: String
  field :model_correlation_matrix, type: String
  field :feature_dictionary, type: String

  belongs_to :kaggle_competition
end
