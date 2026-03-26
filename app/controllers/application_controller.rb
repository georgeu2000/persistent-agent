class ApplicationController < ActionController::Base
  # Only allow modern browsers supporting webp images, web push, badges, import maps, CSS nesting, and CSS :has.
  allow_browser versions: :modern

  # Changes to the importmap will invalidate the etag for HTML responses
  stale_when_importmap_changes

  before_action :persist_competition_filter

  helper_method :current_competition_id

  def current_competition_id
    session[:competition_id]
  end

  private

  def persist_competition_filter
    if params.key?(:competition_id)
      session[:competition_id] = params[:competition_id].presence
    end
  end
end
