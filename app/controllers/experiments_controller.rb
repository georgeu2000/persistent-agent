class ExperimentsController < ApplicationController
  def index
    @experiments = Experiment.order(created_at: :desc)
  end

  def destroy
    Experiment.find(params[:id]).destroy
    redirect_to experiments_path
  end
end
