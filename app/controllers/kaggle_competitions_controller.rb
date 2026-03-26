class KaggleCompetitionsController < ApplicationController
  def index
    @competitions = KaggleCompetition.order(created_at: :desc)
  end

  def edit
    @competition = KaggleCompetition.find(params[:id])
  end

  def update
    @competition = KaggleCompetition.find(params[:id])
    if @competition.update(competition_params)
      redirect_to kaggle_competitions_path
    else
      render :edit
    end
  end

  def destroy
    KaggleCompetition.find(params[:id]).destroy
    redirect_to kaggle_competitions_path
  end

  private

  def competition_params
    params.require(:kaggle_competition).permit(:name, :slug, :metric, :higher_is_better)
  end
end
