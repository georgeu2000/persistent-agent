class CompetitionSummariesController < ApplicationController
  def index
    @competitions = KaggleCompetition.order(name: :asc)
    @summaries = @competitions.map { |c| [ c, CompetitionSummary.new(c) ] }
  end

  def show
    @competition = KaggleCompetition.find(params[:kaggle_competition_id])
    @summary = CompetitionSummary.new(@competition)

    respond_to do |format|
      format.html
      format.json { render json: @summary.as_json }
    end
  end
end
