import ts from "typescript-eslint";
export default ts.config(...ts.configs.recommended, {
  rules: {
    "@typescript-eslint/no-unused-vars": [
      "error",
      { argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
    ],
    "@typescript-eslint/no-explicit-any": "error",
    "no-console": "error",
  },
});
