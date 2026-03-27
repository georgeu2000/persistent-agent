module ApplicationHelper
  MODEL_COLORS = {
    "xgboost" => "model-blue",
    "catboost" => "model-purple",
    "lightgbm" => "model-green",
    "hist_gradient_boosting" => "model-amber"
  }.freeze

  ENSEMBLE_META_KEYS = %w[model models weights features].freeze
  STACKING_META_KEYS = %w[model base_models meta_model features].freeze

  def render_hash(hash)
    return "" if hash.nil?

    model_type = hash["model"] || hash[:model]
    features = hash["features"] || hash[:features]

    parts = []
    if model_type == "ensemble"
      parts << render_ensemble(hash)
    elsif model_type == "stacking"
      parts << render_stacking(hash)
    elsif model_type
      parts << render(partial: "experiments/model_card", locals: { item: hash.except("features", :features) })
    else
      parts << safe_join(hash.map { |k, v| content_tag(:div, "#{k}: #{v}", class: "config-entry") })
    end
    parts << render_features(features) if features.present?
    safe_join(parts)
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

  def render_features(features)
    return "" if features.blank?

    tags = []

    log_cols = features["log_transform"] || []
    tags << "log(#{log_cols.length})" if log_cols.any?

    interactions = features["interactions"] || []
    tags << "#{interactions.length} interact" if interactions.any?

    polynomial = features["polynomial"] || []
    tags << "poly(#{polynomial.length})" if polynomial.any?

    aggregations = features["aggregations"]
    if aggregations.is_a?(Array) && aggregations.any?
      tags.concat(aggregations)
    elsif aggregations.is_a?(Hash) && aggregations.any?
      tags.concat(aggregations.keys)
    end

    te_cols = features["target_encode"] || []
    tags << "te(#{te_cols.length})" if te_cols.any?

    outlier = features["outlier_filter"]
    tags << "outlier_filter" if outlier.present?

    row_filter = features["row_filter"]
    tags << "row_filter" if row_filter.present?

    imputation = features["imputation"]
    tags << "impute(#{imputation})" if imputation.present?

    post_process = features["post_process"]
    tags << "post(#{post_process})" if post_process.present?

    drop_cols = features["drop_columns"] || []
    tags << "drop #{drop_cols.length}" if drop_cols.any?

    te_smoothing = features["te_smoothing"]
    tags << "te_smooth(#{te_smoothing})" if te_smoothing.present?

    tags << "combine_train_test" if features["combine_train_test"]

    content_tag(:div, class: "features-summary") do
      content_tag(:span, "features", class: "features-label") +
        safe_join(tags.map { |t| content_tag(:span, t, class: "features-tag") })
    end
  end

  def render_stacking(config)
    base_models = config["base_models"] || config[:base_models] || []
    meta_model = config["meta_model"] || config[:meta_model]
    extra = config.except(*STACKING_META_KEYS)

    parts = []
    extra.each do |k, v|
      parts << content_tag(:div, class: "config-entry") do
        content_tag(:strong, "#{k}: ") + h(v.to_s)
      end
    end
    parts << content_tag(:div, "base models", class: "stacking-label")
    base_models.each do |item|
      parts << render(partial: "experiments/model_card", locals: { item: item })
    end
    if meta_model
      parts << content_tag(:div, "meta model", class: "stacking-label")
      parts << render(partial: "experiments/model_card", locals: { item: meta_model })
    end
    safe_join(parts)
  end

  def render_ensemble(config)
    sub_models = config["models"] || config[:models] || []
    weights = config["weights"] || config[:weights]
    meta = config.except(*ENSEMBLE_META_KEYS)

    parts = []
    meta.each do |k, v|
      parts << content_tag(:div, class: "config-entry") do
        content_tag(:strong, "#{k}: ") + h(v.to_s)
      end
    end
    sub_models.each_with_index do |item, i|
      weight_tag = if weights&.at(i)
        content_tag(:span, "w=#{weights[i]}", class: "features-tag")
      end
      parts << render(partial: "experiments/model_card", locals: { item: item })
      parts << weight_tag if weight_tag
    end
    safe_join(parts)
  end
end
