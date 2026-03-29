class StructuralInventory
  ALL_BASE_MODELS = %w[
    lightgbm xgboost catboost random_forest extra_trees
    hist_gradient_boosting gradient_boosting ridge sgd
    knn svm mlp naive_bayes lda qda
  ].freeze

  # Models that work well as stacking base models (exclude discriminant/probabilistic)
  PLAUSIBLE_BASE_MODELS = %w[
    lightgbm xgboost catboost random_forest extra_trees
    hist_gradient_boosting gradient_boosting ridge sgd
    knn svm mlp
  ].freeze

  PLAUSIBLE_META_MODELS = %w[ridge logistic_regression sgd lightgbm].freeze

  def self.call(competition)
    new(competition).call
  end

  def initialize(competition)
    @competition = competition
  end

  def call
    experiments = @competition.experiments
      .where(status: "completed")
      .order(created_at: :asc)
      .to_a

    return "" if experiments.empty?

    classified = experiments.map { |e| classify(e) }

    sections = []
    sections << "## STRUCTURAL INVENTORY (auto-generated from #{experiments.size} experiments)"
    sections << ""
    # Classification dimensions (per-experiment labels)
    sections << architecture_section(classified)
    sections << base_model_section(classified, experiments)
    sections << single_model_section(classified)
    sections << meta_learner_section(classified)
    sections << feature_engineering_section(classified)
    sections << fold_count_section(classified)

    # Derived output (computed from the inventory above)
    sections << untried_section(classified)
    sections.compact.join("\n\n")
  end

  private

  def classify(experiment)
    config = experiment.config || {}
    features = config["features"] || {}

    {
      experiment: experiment,
      architecture: classify_architecture(config),
      base_models: classify_base_models(config),
      meta_learner: classify_meta_learner(config),
      feature_sig: classify_features(features),
      n_folds: config["n_folds"] || 3
    }
  end

  def classify_architecture(config)
    case config["model"]
    when "stacking"
      base_count = (config["base_models"] || []).size
      "stacking_#{base_count}"
    when "ensemble"
      model_count = (config["models"] || []).size
      "ensemble_#{model_count}"
    else
      "single"
    end
  end

  def classify_base_models(config)
    models = case config["model"]
    when "stacking"
      (config["base_models"] || []).map { |m| m["model"] }
    when "ensemble"
      (config["models"] || []).map { |m| m["model"] }
    else
      return nil
    end
    models.compact.sort.uniq
  end

  def classify_meta_learner(config)
    return nil unless config["model"] == "stacking"

    meta = config["meta_model"]
    return nil unless meta.is_a?(Hash)

    model_type = meta["model"]
    alpha = meta["alpha"] || meta["C"]
    reg_bucket = if alpha.nil?
      nil
    elsif alpha <= 1.0
      "low"
    elsif alpha <= 5.0
      "medium"
    else
      "high"
    end

    { type: model_type, reg: reg_bucket }
  end

  def classify_features(features)
    {
      log_count: bucket_count((features["log_transform"] || []).size),
      interaction_count: bucket_count((features["interactions"] || []).size),
      te_count: bucket_count((features["target_encode"] || []).size),
      polynomial: features.key?("polynomial"),
      agg_count: bucket_count(count_aggregations(features)),
      imputation: features["imputation"] || "median",
      combine_train_test: !!features["combine_train_test"],
      row_filter: features.key?("row_filter"),
      outlier_filter: features.key?("outlier_filter"),
      clip: classify_clip(features.dig("post_process", "clip"))
    }
  end

  def count_aggregations(features)
    aggs = features["aggregations"]
    case aggs
    when Array then aggs.size
    when Hash then aggs.size
    else 0
    end
  end

  def bucket_count(n)
    case n
    when 0 then "0"
    when 1..3 then "1-3"
    when 4..6 then "4-6"
    else "7+"
    end
  end

  def classify_clip(clip)
    return "none" unless clip.is_a?(Array) && clip.size == 2

    range = (clip[1] - clip[0]).abs
    if range <= 2.0
      "tight"
    elsif range <= 3.5
      "medium"
    else
      "wide"
    end
  end

  def architecture_section(classified)
    counts = Hash.new(0)
    classified.each do |c|
      label = case c[:architecture]
      when /^stacking_(\d+)/ then "Stacking (#{$1} base → meta-learner)"
      when /^ensemble_(\d+)/ then "Weighted ensemble (#{$1} models)"
      when "single" then "Single model"
      end
      counts[label] += 1
    end

    lines = [ "### Model architectures tried:" ]
    counts.sort_by { |_, v| -v }.each do |label, count|
      lines << "- #{label}: #{count} experiments"
    end
    lines.join("\n")
  end

  def base_model_section(classified, experiments)
    combos = Hash.new { |h, k| h[k] = { count: 0, best_lb: nil } }
    higher = @competition.higher_is_better

    classified.each_with_index do |c, i|
      next unless c[:base_models]

      key = "{#{c[:base_models].join(', ')}}"
      combos[key][:count] += 1
      lb = experiments[i].kaggle_public_score
      if lb && (combos[key][:best_lb].nil? || (higher ? lb > combos[key][:best_lb] : lb < combos[key][:best_lb]))
        combos[key][:best_lb] = lb
      end
    end

    return nil if combos.empty?

    lines = [ "### Base model combinations tried (stacking/ensemble):" ]
    combos.sort_by { |_, v| -v[:count] }.each do |key, data|
      lb_str = data[:best_lb] ? " (best LB: #{data[:best_lb].round(5)})" : ""
      lines << "- #{key}: #{data[:count]} experiments#{lb_str}"
    end
    lines.join("\n")
  end

  def single_model_section(classified)
    singles = classified.select { |c| c[:architecture] == "single" }
    return nil if singles.empty?

    counts = Hash.new(0)
    singles.each { |c| counts[c[:experiment].config&.dig("model") || "unknown"] += 1 }

    lines = [ "### Single models tried:" ]
    counts.sort_by { |_, v| -v }.each do |model, count|
      lines << "- #{model}: #{count} #{'experiment'.pluralize(count)}"
    end
    lines.join("\n")
  end

  def meta_learner_section(classified)
    metas = classified.map { |c| c[:meta_learner] }.compact
    return nil if metas.empty?

    by_type = Hash.new { |h, k| h[k] = [] }
    metas.each { |m| by_type[m[:type]] << m[:reg] }

    lines = [ "### Meta-learner types tried:" ]
    by_type.sort_by { |_, v| -v.size }.each do |type, regs|
      reg_str = regs.compact.any? ? " (regularization: #{regs.compact.uniq.join('/')})" : ""
      lines << "- #{type}: #{regs.size} experiments#{reg_str}"
    end
    lines.join("\n")
  end

  def feature_engineering_section(classified)
    sigs = classified.map { |c| c[:feature_sig] }

    lines = [ "### Feature engineering summary:" ]
    lines << "- Log transforms: #{range_str(sigs, :log_count)}"
    lines << "- Interactions: #{range_str(sigs, :interaction_count)}"
    lines << "- Target encoding: #{range_str(sigs, :te_count)}"

    poly_count = sigs.count { |s| s[:polynomial] }
    lines << "- Polynomial: used in #{poly_count}, absent in #{sigs.size - poly_count}"

    imp_counts = sigs.group_by { |s| s[:imputation] }.transform_values(&:size)
    lines << "- Imputation: #{imp_counts.sort_by { |_, v| -v }.map { |k, v| "#{k} (#{v})" }.join(', ')}"

    ctt_true = sigs.count { |s| s[:combine_train_test] }
    lines << "- combine_train_test: true (#{ctt_true}), false (#{sigs.size - ctt_true})"

    rf_count = sigs.count { |s| s[:row_filter] }
    lines << "- row_filter: used in #{rf_count} experiments" if rf_count > 0

    of_count = sigs.count { |s| s[:outlier_filter] }
    lines << "- outlier_filter: used in #{of_count} experiments" if of_count > 0

    clip_counts = sigs.group_by { |s| s[:clip] }.transform_values(&:size)
    lines << "- Clip: #{clip_counts.sort_by { |_, v| -v }.map { |k, v| "#{k} (#{v})" }.join(', ')}"

    lines.join("\n")
  end

  def range_str(sigs, key)
    values = sigs.map { |s| s[key] }.uniq.sort
    values.join(", ") + " bucket(s) used"
  end

  def fold_count_section(classified)
    counts = Hash.new(0)
    classified.each { |c| counts[c[:n_folds]] += 1 }

    lines = [ "### CV fold counts tried:" ]
    counts.sort_by { |k, _| k }.each do |folds, count|
      lines << "- #{folds}-fold: #{count} experiments"
    end
    lines.join("\n")
  end

  def untried_section(classified)
    tried_combos = classified.map { |c| c[:base_models] }.compact.map { |m| m.sort }.uniq
    tried_singles = classified.select { |c| c[:architecture] == "single" }.map { |c| c[:experiment].config&.dig("model") }.compact.uniq

    untried_bases = PLAUSIBLE_BASE_MODELS - tried_combos.flatten.uniq - tried_singles
    untried_3_combos = generate_untried_combos(tried_combos, 3)

    return nil if untried_bases.empty? && untried_3_combos.empty?

    lines = [ "### UNTRIED structural directions:" ]

    if untried_bases.any?
      lines << "Models never used (as single or in any stack/ensemble):"
      untried_bases.each { |m| lines << "  - #{m}" }
    end

    if untried_3_combos.any?
      lines << "3-model stacking combinations never tried (sample):"
      untried_3_combos.first(8).each { |combo| lines << "  - {#{combo.join(', ')}}" }
      lines << "  - ... (#{untried_3_combos.size - 8} more)" if untried_3_combos.size > 8
    end

    lines.join("\n")
  end

  def generate_untried_combos(tried_combos, size)
    tried_set = tried_combos.map { |c| c.sort }.to_set

    # Only generate combos from models that have appeared in at least one experiment
    # plus a few plausible new ones — keeps the list practical
    used_models = tried_combos.flatten.uniq.sort
    candidate_models = (used_models + PLAUSIBLE_BASE_MODELS).uniq.sort

    untried = []
    candidate_models.combination(size).each do |combo|
      sorted = combo.sort
      untried << sorted unless tried_set.include?(sorted)
    end

    untried
  end
end
