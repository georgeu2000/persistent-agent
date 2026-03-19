module ApplicationHelper
  def render_hash(hash)
    return "" if hash.nil?
    hash.map { |k, v| "#{k}: #{v}" }.join("<br>").html_safe
  end
end
