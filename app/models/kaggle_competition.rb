class KaggleCompetition
  include Mongoid::Document
  include Mongoid::Timestamps

  field :name, type: String
  field :slug, type: String
  field :metric, type: String
  field :higher_is_better, type: Boolean

  def data_path
    "data/#{slug}"
  end

  has_many :experiments, dependent: :destroy
end
