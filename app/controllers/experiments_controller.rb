class ExperimentsController < ApplicationController
  def index
    @experiments = Experiment.order(created_at: :desc)
  end
end
