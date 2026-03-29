class ExperimentsController < ApplicationController
  def index
    @competitions = KaggleCompetition.order(name: :asc)
    @current_competition = KaggleCompetition.find_by(id: params[:competition_id] || current_competition_id)
    @experiments = if @current_competition
      @summary = CompetitionSummary.new(@current_competition)
      all_asc = @current_competition.experiments.order(created_at: :asc).pluck(:id)
      @experiment_numbers = all_asc.each_with_index.to_h { |id, i| [ id, i + 1 ] }
      @current_competition.experiments.order(created_at: :desc)
    else
      @experiment_numbers = {}
      Experiment.order(created_at: :desc)
    end
  end

  def destroy
    Experiment.find(params[:id]).destroy
    redirect_to experiments_path(competition_id: params[:competition_id])
  end
end
