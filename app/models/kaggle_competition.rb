class KaggleCompetition
  include Mongoid::Document
  include Mongoid::Timestamps

  field :name, type: String
  field :url, type: String
  field :metric, type: String
  field :data_path, type: String

  has_many :experiments, dependent: :destroy
end
