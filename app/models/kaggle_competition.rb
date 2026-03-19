class KaggleCompetition
  include Mongoid::Document
  include Mongoid::Timestamps

  field :name, type: String
  field :slug, type: String
  field :metric, type: String
  field :data_path, type: String

  has_many :experiments, dependent: :destroy
end
