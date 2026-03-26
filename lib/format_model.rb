def format_model(config)
  if config["model"] == "ensemble"
    models_summary = (config["models"] || []).each_with_index.map { |m, i|
      weight = config["weights"]&.at(i)
      weight_str = weight ? " (weight: #{weight})" : ""
      "  #{i + 1}. #{m['model']}#{weight_str}"
    }.join("\n")
    "ensemble (#{config['n_folds']}-fold)\n#{models_summary}"
  elsif config["model"] == "stacking"
    base_summary = (config["base_models"] || []).each_with_index.map { |m, i|
      "  #{i + 1}. #{m['model']}"
    }.join("\n")
    meta = config["meta_model"]&.fetch("model", "ridge")
    "stacking (#{config['n_folds']}-fold, meta: #{meta})\n#{base_summary}"
  else
    "#{config['model']} (#{config['n_folds']}-fold)"
  end
end
