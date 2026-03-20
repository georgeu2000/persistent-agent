module ApplicationHelper
  MODEL_COLORS = {
    "xgboost" => "model-blue",
    "catboost" => "model-purple",
    "lightgbm" => "model-green",
    "hist_gradient_boosting" => "model-amber"
  }.freeze

  ENSEMBLE_META_KEYS = %w[model models weights].freeze

  def render_hash(hash)
    return "" if hash.nil?

    model_type = hash["model"] || hash[:model]

    if model_type == "ensemble"
      render_ensemble(hash)
    elsif model_type
      render(partial: "experiments/model_card", locals: { item: hash })
    else
      safe_join(hash.map { |k, v| content_tag(:div, "#{k}: #{v}", class: "config-entry") })
    end
  end

  def format_duration(seconds)
    return "" if seconds.nil?

    h = seconds / 3600
    m = (seconds % 3600) / 60
    s = seconds % 60

    parts = []
    parts << "#{h}h" if h > 0
    parts << "#{m}m" if m > 0
    parts << "#{s}s"
    parts.join(" ")
  end

  private

  def render_ensemble(config)
    sub_models = config["models"] || config[:models] || []
    meta = config.except(*ENSEMBLE_META_KEYS)

    parts = []
    meta.each do |k, v|
      parts << content_tag(:div, class: "config-entry") do
        content_tag(:strong, "#{k}: ") + h(v.to_s)
      end
    end
    sub_models.each do |item|
      parts << render(partial: "experiments/model_card", locals: { item: item })
    end
    safe_join(parts)
  end
end
