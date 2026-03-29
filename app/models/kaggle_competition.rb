class KaggleCompetition
  include Mongoid::Document
  include Mongoid::Timestamps

  field :name, type: String
  field :slug, type: String
  field :metric, type: String
  field :higher_is_better, type: Boolean
  field :failed_directions, type: Array

  validates :higher_is_better, inclusion: { in: [ true, false ], message: "must be set (run rake competitions:create)" }

  def data_path
    "data/#{slug}"
  end

  has_many :experiments, dependent: :destroy
end
